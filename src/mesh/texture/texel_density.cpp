/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/texel_density.hpp"

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <mutex>
#include <numeric>
#include <unordered_map>

namespace geosun::splat::mesh {

    namespace {

        constexpr double kMinIncidenceCos = 0.15;
        constexpr float kRefineGsdRatio = 0.7f;
        constexpr float kRefineTexelGain = 1.5f;
        constexpr float kRefineMinFactor = 0.5f;
        constexpr float kRelaxMaxFactor = 4.0f;
        constexpr std::uint32_t kInvalidCam = std::numeric_limits<std::uint32_t>::max();
        constexpr std::size_t kFaceGrain = 2048u;

        struct CpuProjection {
            double u = 0.0;
            double v = 0.0;
            double nu = 0.0; // pixels per meter perpendicular to the viewing ray
            bool valid = false;
        };

        // Host mirror of `mesh::project_world_point` restricted to what texel density needs.
        // Lens distortion is intentionally ignored: texel density only compares cameras
        // relative to each other, and distortion scales pixels by < 3% near the principal point.
        [[nodiscard]] CpuProjection project_point(
            const MeshCameraView& view,
            const glm::dvec3& world) noexcept {
            CpuProjection out;
            if (view.width <= 0 || view.height <= 0) {
                return out;
            }
            const auto& m = view.viewmat0;
            const glm::dvec3 p{
                m[0] * world.x + m[1] * world.y + m[2] * world.z + m[3],
                m[4] * world.x + m[5] * world.y + m[6] * world.z + m[7],
                m[8] * world.x + m[9] * world.y + m[10] * world.z + m[11]};
            const double fx = static_cast<double>(view.fx);
            const double fy = static_cast<double>(view.fy);
            const double cx = static_cast<double>(view.cx);
            const double cy = static_cast<double>(view.cy);

            if (view.camera_model == core::CameraModelType::PINHOLE) {
                if (!(p.z > 1e-6)) {
                    return out;
                }
                const double inv_z = 1.0 / p.z;
                out.u = fx * p.x * inv_z + cx;
                out.v = fy * p.y * inv_z + cy;
                out.nu = std::sqrt(fx * fy) * inv_z;
            } else if (view.camera_model == core::CameraModelType::FISHEYE ||
                       view.camera_model == core::CameraModelType::THIN_PRISM_FISHEYE) {
                const double r = std::hypot(p.x, p.y);
                const double len = std::sqrt(r * r + p.z * p.z);
                if (!(len > 1e-6)) {
                    return out;
                }
                const double theta = std::atan2(r, p.z);
                const double t2 = theta * theta;
                const double k1 = view.radial[0];
                const double k2 = view.radial[1];
                const double k3 = view.radial[2];
                const double k4 = view.radial[3];
                const double poly = 1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)));
                const double theta_d = theta * poly;
                const double inv_r = (r > 1e-9) ? (1.0 / r) : 0.0;
                out.u = fx * theta_d * p.x * inv_r + cx;
                out.v = fy * theta_d * p.y * inv_r + cy;
                out.nu = std::sqrt(fx * fy) / len;
            } else if (view.camera_model == core::CameraModelType::EQUIRECTANGULAR) {
                const double len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
                if (!(len > 1e-6)) {
                    return out;
                }
                const double sin_elev = std::clamp(p.y / len, -1.0, 1.0);
                const double cos_elev = std::max(std::sqrt(std::max(0.0, 1.0 - sin_elev * sin_elev)), 1e-4);
                constexpr double kTwoPiSq = 2.0 * 3.14159265358979323846 * 3.14159265358979323846;
                const double det = (static_cast<double>(view.width) * static_cast<double>(view.height)) /
                                   (kTwoPiSq * len * len * cos_elev);
                if (!(det > 0.0)) {
                    return out;
                }
                out.nu = std::sqrt(det);
                const double phi = std::atan2(p.x, -p.z);
                const double u01 = 0.5 + phi / (2.0 * 3.14159265358979323846);
                const double v01 = 0.5 - std::asin(sin_elev) / 3.14159265358979323846;
                out.u = u01 * static_cast<double>(view.width);
                out.v = v01 * static_cast<double>(view.height);
            } else {
                return out;
            }

            if (!(out.nu > 0.0) || !std::isfinite(out.nu) ||
                !std::isfinite(out.u) || !std::isfinite(out.v)) {
                return out;
            }
            if (out.u < 0.0 || out.v < 0.0 ||
                out.u >= static_cast<double>(view.width) ||
                out.v >= static_cast<double>(view.height)) {
                return out;
            }
            out.valid = true;
            return out;
        }

        [[nodiscard]] glm::dvec3 camera_center_of(const MeshCameraView& view) noexcept {
            const auto& m = view.viewmat0;
            return glm::dvec3{
                -(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]),
                -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11])};
        }

        // GSD-driven texel window; every bound is a multiple of the node base texel.
        [[nodiscard]] float texel_for_gsd(const double gsd, const float base) noexcept {
            const double r = gsd / static_cast<double>(base);
            if (r < static_cast<double>(kRefineGsdRatio)) {
                return static_cast<float>(std::clamp(
                    kRefineTexelGain * gsd,
                    static_cast<double>(kRefineMinFactor) * base,
                    static_cast<double>(base)));
            }
            if (r > 1.0) {
                return static_cast<float>(std::clamp(
                    gsd,
                    static_cast<double>(base),
                    static_cast<double>(kRelaxMaxFactor) * base));
            }
            return base;
        }

        [[nodiscard]] std::uint8_t rgb_to_gray(
            const std::uint8_t* rgb,
            const int channels,
            const std::size_t pixel) noexcept {
            const std::size_t o = pixel * static_cast<std::size_t>(channels);
            const int r = rgb[o];
            const int g = (channels > 1) ? rgb[o + 1] : r;
            const int b = (channels > 2) ? rgb[o + 2] : r;
            return static_cast<std::uint8_t>((299 * r + 587 * g + 114 * b) / 1000);
        }

        // 3x3 Sobel magnitude in normalized [0, 1] gray units per preview pixel.
        [[nodiscard]] double sobel_magnitude(
            const std::uint8_t* gray,
            const int width,
            const int height,
            const int px,
            const int py) noexcept {
            if (px < 1 || py < 1 || px >= width - 1 || py >= height - 1) {
                return 0.0;
            }
            const auto at = [&](const int x, const int y) noexcept {
                return static_cast<double>(gray[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) +
                                               static_cast<std::size_t>(x)]);
            };
            const double gx = (at(px + 1, py - 1) + 2.0 * at(px + 1, py) + at(px + 1, py + 1)) -
                              (at(px - 1, py - 1) + 2.0 * at(px - 1, py) + at(px - 1, py + 1));
            const double gy = (at(px - 1, py + 1) + 2.0 * at(px, py + 1) + at(px + 1, py + 1)) -
                              (at(px - 1, py - 1) + 2.0 * at(px, py - 1) + at(px + 1, py - 1));
            return std::sqrt(gx * gx + gy * gy) / (8.0 * 255.0);
        }

    } // namespace

    struct PhotoGradientCache::Impl {
        struct Entry {
            std::vector<std::uint8_t> gray;
            int width = 0;
            int height = 0;
            bool attempted = false;
        };

        int preview_max_width = 384;
        std::mutex mu;
        std::unordered_map<const core::Camera*, std::unique_ptr<Entry>> entries;
    };

    PhotoGradientCache::PhotoGradientCache(const int preview_max_width)
        : impl_(std::make_unique<Impl>()) {
        impl_->preview_max_width = std::max(64, preview_max_width);
    }

    PhotoGradientCache::~PhotoGradientCache() = default;

    int PhotoGradientCache::preview_max_width() const noexcept {
        return impl_->preview_max_width;
    }

    PhotoGradientCache::GrayPreview PhotoGradientCache::get(const core::Camera& camera) {
        std::lock_guard<std::mutex> lock(impl_->mu);
        const auto found = impl_->entries.find(&camera);
        if (found != impl_->entries.end()) {
            const Impl::Entry& e = *found->second;
            return e.attempted && !e.gray.empty()
                       ? GrayPreview{e.gray.data(), e.width, e.height}
                       : GrayPreview{};
        }

        auto entry = std::make_unique<Impl::Entry>();
        entry->attempted = true;
        if (!camera.image_path().empty()) {
            const auto [ptr, w, h, channels] =
                core::load_image_dct_preview(camera.image_path(), impl_->preview_max_width);
            if (ptr != nullptr && w > 0 && h > 0 && channels > 0) {
                entry->width = w;
                entry->height = h;
                entry->gray.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
                const std::size_t count = entry->gray.size();
                for (std::size_t i = 0; i < count; ++i) {
                    entry->gray[i] = rgb_to_gray(ptr, channels, i);
                }
            }
            if (ptr != nullptr) {
                core::free_image(ptr);
            }
        }

        const Impl::Entry& stored = *entry;
        auto inserted = impl_->entries.emplace(&camera, std::move(entry));
        (void)inserted;
        return stored.attempted && !stored.gray.empty()
                   ? GrayPreview{stored.gray.data(), stored.width, stored.height}
                   : GrayPreview{};
    }

    std::expected<TexelDensityContext, std::string> build_texel_density_context(
        const std::vector<std::shared_ptr<core::Camera>>& cameras,
        const int preview_max_width,
        const bool use_photo_gradient,
        std::stop_token stop) {
        TexelDensityContext ctx;
        ctx.views.reserve(cameras.size());
        if (use_photo_gradient && preview_max_width > 0) {
            ctx.gradients = std::make_shared<PhotoGradientCache>(preview_max_width);
        }

        for (std::size_t ci = 0; ci < cameras.size(); ++ci) {
            if (stop.stop_requested()) {
                return std::unexpected("Texel density context cancelled");
            }
            const core::Camera* cam = cameras[ci].get();
            if (cam == nullptr) {
                continue;
            }
            const int native_w = (cam->camera_width() > 0) ? cam->camera_width() : cam->image_width();
            const int native_h = (cam->camera_height() > 0) ? cam->camera_height() : cam->image_height();
            if (native_w <= 0 || native_h <= 0) {
                continue;
            }
            try {
                TexelDensityContext::View view;
                view.camera = cam;
                view.native = make_mesh_camera_view(*cam, native_w, native_h);
                view.center = camera_center_of(view.native);
                if (ctx.gradients) {
                    const double scale = std::min(
                        1.0,
                        static_cast<double>(ctx.gradients->preview_max_width()) /
                            static_cast<double>(native_w));
                    const int pw = std::max(32, static_cast<int>(std::lround(static_cast<double>(native_w) * scale)));
                    const int ph = std::max(32, static_cast<int>(std::lround(static_cast<double>(native_h) * scale)));
                    view.preview = make_mesh_camera_view(*cam, pw, ph);
                }
                ctx.views.push_back(std::move(view));
            } catch (const std::exception& e) {
                LOG_DEBUG("Mesh: texel density skipped camera {}: {}", ci, e.what());
            }
        }

        if (ctx.views.empty()) {
            return std::unexpected("Texel density requires at least one valid camera");
        }
        return ctx;
    }

    std::expected<FaceTexelDensity, std::string> compute_face_texel_density(
        const TriangleMesh& mesh,
        const TexelDensityContext& context,
        const glm::dvec3& region_center,
        const double region_radius,
        const TexelDensityOptions& options,
        std::stop_token stop) {
        const float base = options.base_texel_size;
        if (!std::isfinite(base) || base <= 0.0f) {
            return std::unexpected(std::format(
                "Invalid texel density base texel {}: must be finite and positive", base));
        }
        if (!std::isfinite(options.budget_ratio) || options.budget_ratio < 1.0f) {
            return std::unexpected(std::format(
                "Invalid texel density budget ratio {}: must be finite and >= 1",
                options.budget_ratio));
        }

        FaceTexelDensity out;
        const std::size_t face_count = mesh.faces.size();
        out.texel.assign(face_count, base);
        out.edge_density.assign(face_count, 0.0f);
        if (face_count == 0u || context.views.empty()) {
            return out;
        }
        if (stop.stop_requested()) {
            return std::unexpected("Texel density cancelled");
        }

        // Candidate cameras: the ones physically closest to this node, since the smallest GSD
        // is essentially always produced by a nearby view for photogrammetric captures.
        std::vector<std::size_t> cand(context.views.size());
        std::iota(cand.begin(), cand.end(), std::size_t{0});
        const std::size_t keep = std::clamp<std::size_t>(
            (options.max_cameras_per_node > 0u) ? options.max_cameras_per_node : context.views.size(),
            1u,
            context.views.size());
        if (cand.size() > keep) {
            std::vector<double> dist(cand.size(), 0.0);
            for (std::size_t i = 0; i < cand.size(); ++i) {
                dist[i] = std::max(0.0, glm::length(context.views[i].center - region_center) - region_radius);
            }
            std::partial_sort(
                cand.begin(),
                cand.begin() + static_cast<std::ptrdiff_t>(keep),
                cand.end(),
                [&](const std::size_t a, const std::size_t b) noexcept {
                    return (dist[a] != dist[b]) ? (dist[a] < dist[b]) : (a < b);
                });
            cand.resize(keep);
        }
        out.stats.candidate_cameras = cand.size();

        const std::size_t vert_count = mesh.vertices.size();
        std::vector<float> face_gsd(face_count, std::numeric_limits<float>::quiet_NaN());
        std::vector<std::uint32_t> best_cam(face_count, kInvalidCam);

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0u, face_count, kFaceGrain),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t fi = range.begin(); fi < range.end(); ++fi) {
                    const glm::uvec3& f = mesh.faces[fi];
                    if (f.x >= vert_count || f.y >= vert_count || f.z >= vert_count) {
                        continue;
                    }
                    const glm::dvec3 p0{mesh.vertices[f.x]};
                    const glm::dvec3 p1{mesh.vertices[f.y]};
                    const glm::dvec3 p2{mesh.vertices[f.z]};
                    const glm::dvec3 n_raw = glm::cross(p1 - p0, p2 - p0);
                    const double n_len = glm::length(n_raw);
                    if (!(n_len > 1e-12) || !std::isfinite(n_len)) {
                        continue;
                    }
                    const glm::dvec3 normal = n_raw / n_len;
                    const glm::dvec3 centroid = (p0 + p1 + p2) / 3.0;

                    double best_gsd = std::numeric_limits<double>::infinity();
                    std::uint32_t best_index = kInvalidCam;
                    for (const std::size_t ci : cand) {
                        const TexelDensityContext::View& view = context.views[ci];
                        const glm::dvec3 offset = centroid - view.center;
                        const double dist = glm::length(offset);
                        if (!(dist > 1e-6)) {
                            continue;
                        }
                        const double cos_incidence = std::abs(glm::dot(normal, offset / dist));
                        if (cos_incidence < kMinIncidenceCos) {
                            continue;
                        }
                        const CpuProjection proj = project_point(view.native, centroid);
                        if (!proj.valid) {
                            continue;
                        }
                        const double gsd = (1.0 / proj.nu) / cos_incidence;
                        if (gsd < best_gsd) {
                            best_gsd = gsd;
                            best_index = static_cast<std::uint32_t>(ci);
                        }
                    }
                    if (best_index != kInvalidCam) {
                        face_gsd[fi] = static_cast<float>(best_gsd);
                        best_cam[fi] = best_index;
                    }
                }
            });
        if (stop.stop_requested()) {
            return std::unexpected("Texel density cancelled");
        }

        // Photo edge density on the per-face best view, sampled from one shared grayscale
        // preview per camera so every photo is decoded at most once per export.
        if (context.gradients) {
            std::vector<std::vector<std::uint32_t>> buckets(context.views.size());
            for (std::size_t fi = 0; fi < face_count; ++fi) {
                if (best_cam[fi] != kInvalidCam) {
                    buckets[best_cam[fi]].push_back(static_cast<std::uint32_t>(fi));
                }
            }
            std::size_t sampled = 0u;
            for (const std::size_t ci : cand) {
                const auto& faces = buckets[ci];
                if (faces.empty()) {
                    continue;
                }
                const TexelDensityContext::View& view = context.views[ci];
                if (view.camera == nullptr || view.preview.width <= 0 || view.preview.height <= 0) {
                    continue;
                }
                const auto preview = context.gradients->get(*view.camera);
                if (!preview.valid()) {
                    continue;
                }
                const double native_w = static_cast<double>(
                    (view.camera->camera_width() > 0) ? view.camera->camera_width() : view.camera->image_width());
                const double preview_to_native = native_w / static_cast<double>(preview.width);

                for (const std::uint32_t fi : faces) {
                    const glm::uvec3& f = mesh.faces[fi];
                    const glm::dvec3 centroid = (glm::dvec3{mesh.vertices[f.x]} +
                                                 glm::dvec3{mesh.vertices[f.y]} +
                                                 glm::dvec3{mesh.vertices[f.z]}) / 3.0;
                    const CpuProjection proj = project_point(view.preview, centroid);
                    if (!proj.valid) {
                        continue;
                    }
                    const int px = static_cast<int>(proj.u);
                    const int py = static_cast<int>(proj.v);
                    const double mag = sobel_magnitude(
                        preview.gray, preview.width, preview.height, px, py);
                    if (!(mag > 0.0)) {
                        continue;
                    }
                    const double preview_gsd =
                        static_cast<double>(face_gsd[fi]) * preview_to_native;
                    if (!(preview_gsd > 1e-9)) {
                        continue;
                    }
                    out.edge_density[fi] = static_cast<float>(mag / preview_gsd);
                    ++sampled;
                }
            }
            out.stats.gradient_sampled_faces = sampled;
        }

        // GSD -> texel window, then a global pixel-area budget: relaxed (coarser) patches
        // release budget first, the remaining candidates are admitted by descending edge
        // density (finest GSD first when no photo sample was available).
        double total_area = 0.0;
        double base_px = 0.0;
        double relaxed_px = 0.0;
        double relaxed_savings = 0.0;
        double relaxed_area = 0.0;
        double relax_candidate_area = 0.0;
        std::vector<std::uint32_t> refined;
        std::vector<float> gsd_samples;
        for (std::size_t fi = 0; fi < face_count; ++fi) {
            const glm::uvec3& f = mesh.faces[fi];
            if (f.x >= vert_count || f.y >= vert_count || f.z >= vert_count) {
                continue;
            }
            const glm::dvec3 p0{mesh.vertices[f.x]};
            const glm::dvec3 p1{mesh.vertices[f.y]};
            const glm::dvec3 p2{mesh.vertices[f.z]};
            const double area = 0.5 * glm::length(glm::cross(p1 - p0, p2 - p0));
            if (!(area > 0.0) || !std::isfinite(area)) {
                continue;
            }
            total_area += area;
            const double face_base_px = area / (static_cast<double>(base) * base);
            base_px += face_base_px;

            const float gsd_f = face_gsd[fi];
            if (!std::isfinite(gsd_f) || !(gsd_f > 0.0f)) {
                relaxed_px += face_base_px;
                continue;
            }
            gsd_samples.push_back(gsd_f);
            const float texel = texel_for_gsd(static_cast<double>(gsd_f), base);
            if (texel > base) {
                relax_candidate_area += area;
                if (options.allow_coarsen) {
                    const double px = area / (static_cast<double>(texel) * texel);
                    relaxed_px += px;
                    relaxed_savings += std::max(0.0, face_base_px - px);
                    relaxed_area += area;
                    // Sparse patches are coarsened immediately; the released pixels become budget
                    // for the refined candidates below.
                    out.texel[fi] = texel;
                    continue;
                }
            }
            relaxed_px += face_base_px;
            if (texel < base) {
                refined.push_back(static_cast<std::uint32_t>(fi));
            }
        }

        out.stats.visible_faces = gsd_samples.size();
        out.stats.surface_area = static_cast<float>(total_area);
        out.stats.relaxed_area_fraction =
            (total_area > 0.0) ? static_cast<float>(relaxed_area / total_area) : 0.0f;
        out.stats.relax_candidate_area_fraction =
            (total_area > 0.0) ? static_cast<float>(relax_candidate_area / total_area) : 0.0f;
        if (!gsd_samples.empty()) {
            const std::size_t mid = gsd_samples.size() / 2u;
            std::nth_element(gsd_samples.begin(),
                             gsd_samples.begin() + static_cast<std::ptrdiff_t>(mid),
                             gsd_samples.end());
            out.stats.median_gsd = gsd_samples[mid];
        }

        if (base_px > 0.0 && !refined.empty()) {
            const double budget_px = static_cast<double>(options.budget_ratio) * base_px + relaxed_savings;
            double remaining = budget_px - relaxed_px;
            std::sort(refined.begin(), refined.end(), [&](const std::uint32_t a, const std::uint32_t b) noexcept {
                const float ea = out.edge_density[a];
                const float eb = out.edge_density[b];
                if (ea != eb) {
                    return ea > eb;
                }
                const float ga = face_gsd[a];
                const float gb = face_gsd[b];
                if (ga != gb) {
                    return ga < gb;
                }
                return a < b;
            });
            for (const std::uint32_t fi : refined) {
                const glm::uvec3& f = mesh.faces[fi];
                const glm::dvec3 p0{mesh.vertices[f.x]};
                const glm::dvec3 p1{mesh.vertices[f.y]};
                const glm::dvec3 p2{mesh.vertices[f.z]};
                const double area = 0.5 * glm::length(glm::cross(p1 - p0, p2 - p0));
                const float texel = texel_for_gsd(static_cast<double>(face_gsd[fi]), base);
                const double px = area / (static_cast<double>(texel) * texel);
                const double extra = std::max(0.0, px - area / (static_cast<double>(base) * base));
                if (extra <= remaining) {
                    out.texel[fi] = texel;
                    remaining -= extra;
                }
            }
        }

        double used_px = 0.0;
        double refined_area = 0.0;
        for (std::size_t fi = 0; fi < face_count; ++fi) {
            const glm::uvec3& f = mesh.faces[fi];
            if (f.x >= vert_count || f.y >= vert_count || f.z >= vert_count) {
                continue;
            }
            const glm::dvec3 p0{mesh.vertices[f.x]};
            const glm::dvec3 p1{mesh.vertices[f.y]};
            const glm::dvec3 p2{mesh.vertices[f.z]};
            const double area = 0.5 * glm::length(glm::cross(p1 - p0, p2 - p0));
            if (!(area > 0.0) || !std::isfinite(area)) {
                continue;
            }
            const double t = static_cast<double>(out.texel[fi]);
            used_px += area / (t * t);
            if (out.texel[fi] < base) {
                refined_area += area;
            }
        }
        out.stats.pixel_budget_ratio =
            (base_px > 0.0) ? static_cast<float>(used_px / base_px) : 1.0f;
        out.stats.refined_area_fraction =
            (total_area > 0.0) ? static_cast<float>(refined_area / total_area) : 0.0f;

        LOG_DEBUG("Mesh: texel density ({} faces, {} cams, base {:.4f} m): median GSD {:.4f} m, "
                  "refined {:.1f}%, relaxed {:.1f}%, atlas pixels x{:.3f}",
                  face_count, cand.size(), base,
                  out.stats.median_gsd,
                  100.0f * out.stats.refined_area_fraction,
                  100.0f * out.stats.relaxed_area_fraction,
                  out.stats.pixel_budget_ratio);
        return out;
    }

} // namespace geosun::splat::mesh
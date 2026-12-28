/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/uv_unwrap.hpp"

#include "core/logger.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/partitioner.h>

#include <xatlas/xatlas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr double kMinCrossLength = 1e-12;
        constexpr std::uint32_t kInvalidIdx = std::numeric_limits<std::uint32_t>::max();
        // Smallest atlas page the pipeline emits: below this the mip chain has no room to survive padding.
        constexpr int kMinPageSize = 256;
        // Texels kept between the packed content and the page border, on top of `padding`, so the
        // outermost chart texels still have a full padding ring inside the page.
        constexpr double kPageEdgeMargin = 2.0;

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        struct AtlasDeleter {
            void operator()(xatlas::Atlas* atlas) const noexcept {
                if (atlas != nullptr) {
                    xatlas::Destroy(atlas);
                }
            }
        };

        bool keep_going(xatlas::ProgressCategory, int, void* user) {
            return !static_cast<const std::stop_token*>(user)->stop_requested();
        }

        // Charting runs on a lightly Laplacian-smoothed copy of the mesh. The 1-2 cm micro-facets of a
        // reconstructed surface jitter the face normals enough that xatlas stops chart growth after a
        // handful of faces, and a chart of 9 faces is a 50 texel square that mip filtering destroys.
        // Smoothing only feeds chart growth and parameterization; the emitted vertices keep their
        // original positions.
        void smooth_for_charting(
            const std::vector<glm::uvec3>& faces,
            std::vector<glm::dvec3>& positions) {
            constexpr int kIterations = 6;
            constexpr double kLambda = 0.6;
            const std::size_t vert_count = positions.size();
            if (vert_count == 0u || faces.empty()) {
                return;
            }

            std::vector<std::uint32_t> offsets(vert_count + 1u, 0u);
            for (const glm::uvec3& f : faces) {
                for (int e = 0; e < 3; ++e) {
                    offsets[static_cast<std::size_t>(f[e]) + 1u] += 2u;
                }
            }
            for (std::size_t i = 1u; i <= vert_count; ++i) {
                offsets[i] += offsets[i - 1u];
            }
            std::vector<std::uint32_t> neighbours(offsets.back());
            std::vector<std::uint32_t> cursor = offsets;
            for (const glm::uvec3& f : faces) {
                for (int e = 0; e < 3; ++e) {
                    const std::uint32_t a = f[e];
                    const std::uint32_t b = f[(e + 1) % 3];
                    neighbours[cursor[a]++] = b;
                    neighbours[cursor[b]++] = a;
                }
            }

            std::vector<glm::dvec3> next(vert_count);
            for (int it = 0; it < kIterations; ++it) {
                for (std::size_t v = 0u; v < vert_count; ++v) {
                    const std::uint32_t beg = offsets[v];
                    const std::uint32_t end = offsets[v + 1u];
                    if (end == beg) {
                        next[v] = positions[v];
                        continue;
                    }
                    glm::dvec3 sum(0.0);
                    for (std::uint32_t i = beg; i < end; ++i) {
                        sum += positions[neighbours[i]];
                    }
                    const glm::dvec3 average = sum / static_cast<double>(end - beg);
                    next[v] = positions[v] * (1.0 - kLambda) + average * kLambda;
                }
                positions.swap(next);
            }
        }

        // Smallest power-of-two page holding `extent` texels of content plus the bilinear/mip padding.
        [[nodiscard]] int page_side_for(
            const double extent,
            const int padding,
            const int max_page) noexcept {
            const double need = extent + 2.0 * (static_cast<double>(padding) + kPageEdgeMargin);
            if (need <= static_cast<double>(kMinPageSize)) {
                return std::min(kMinPageSize, max_page);
            }
            int side = kMinPageSize;
            while (side < max_page && static_cast<double>(side) < need) {
                side *= 2;
            }
            return side;
        }

    } // namespace

    // Charts are segmented and packed by xatlas: it grows charts along the surface while bounding
    // normal deviation, then parameterizes each chart with LSCM and packs it with a texel budget.
    // The previous in-house planar projection had to reject any triangle whose projection overlapped
    // an already accepted one, which on noisy reconstruction meshes (1-2 cm micro-facets) collapsed
    // charts down to single triangles: tens of thousands of isolated 9x10 px islands per page, so
    // bilinear/mip sampling immediately read the 8 texel padding and every viewer showed a blur.
    std::expected<UnwrapResult, std::string> unwrap_mesh_uvs(
        const TriangleMesh& input,
        const float texel_size,
        const int max_page_size,
        const int padding,
        std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }
        if (padding < 0) {
            return std::unexpected(std::format(
                "Invalid UV padding {}: must be non-negative", padding));
        }
        if (max_page_size <= 0) {
            return std::unexpected(std::format(
                "Invalid max_page_size {}: must be positive", max_page_size));
        }
        if (max_page_size <= padding * 2) {
            return std::unexpected(std::format(
                "Invalid max_page_size {} for padding {}: page size must exceed 2 * padding",
                max_page_size, padding));
        }
        if (!std::isfinite(texel_size) || texel_size < 0.0f) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: must be finite and non-negative", texel_size));
        }
        const double requested_tpu = (texel_size > 0.0f) ? (1.0 / static_cast<double>(texel_size)) : 0.0;
        if (texel_size > 0.0f && !std::isfinite(requested_tpu)) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: 1.0 / texel_size is not finite", texel_size));
        }

        const bool has_normals = !input.normals.empty();
        if (has_normals && input.normals.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh normals count ({}) does not match vertices count ({})",
                input.normals.size(), input.vertices.size()));
        }
        const bool has_colors = !input.colors.empty();
        if (has_colors && input.colors.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh colors count ({}) does not match vertices count ({})",
                input.colors.size(), input.vertices.size()));
        }

        const auto t_start = std::chrono::steady_clock::now();
        UnwrapResult result;
        const std::size_t input_vert_count = input.vertices.size();

        std::vector<std::uint32_t> orig_to_compact(input_vert_count, kInvalidIdx);
        std::vector<std::uint32_t> compact_to_orig;
        std::vector<glm::dvec3> compact_pos;
        std::vector<glm::uvec3> compact_faces;
        compact_faces.reserve(input.faces.size());

        auto remap_vertex = [&](const std::uint32_t orig_idx) -> std::uint32_t {
            std::uint32_t& slot = orig_to_compact[orig_idx];
            if (slot != kInvalidIdx) {
                return slot;
            }
            const std::uint32_t next = static_cast<std::uint32_t>(compact_pos.size());
            slot = next;
            compact_to_orig.push_back(orig_idx);
            compact_pos.push_back(glm::dvec3(input.vertices[orig_idx]));
            return next;
        };

        double total_surface_area = 0.0;
        for (const glm::uvec3& face : input.faces) {
            if (face.x >= input_vert_count || face.y >= input_vert_count || face.z >= input_vert_count) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            if (face.x == face.y || face.y == face.z || face.z == face.x) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::vec3& p0 = input.vertices[face.x];
            const glm::vec3& p1 = input.vertices[face.y];
            const glm::vec3& p2 = input.vertices[face.z];
            if (!is_finite_vec3(p0) || !is_finite_vec3(p1) || !is_finite_vec3(p2)) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::dvec3 e1 = glm::dvec3(p1) - glm::dvec3(p0);
            const glm::dvec3 e2 = glm::dvec3(p2) - glm::dvec3(p0);
            const glm::dvec3 cross_v = glm::cross(e1, e2);
            const double cross_len = glm::length(cross_v);
            if (!std::isfinite(cross_len) || cross_len <= kMinCrossLength) {
                ++result.dropped_degenerate_faces;
                continue;
            }

            if (compact_pos.size() + 3u >= kInvalidIdx ||
                compact_faces.size() >= static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) / 3u) {
                return std::unexpected("Input mesh exceeds 32-bit UV vertex/index limit");
            }

            const std::uint32_t c0 = remap_vertex(face.x);
            const std::uint32_t c1 = remap_vertex(face.y);
            const std::uint32_t c2 = remap_vertex(face.z);
            compact_faces.emplace_back(c0, c1, c2);
            total_surface_area += 0.5 * cross_len;
        }

        if (compact_faces.empty()) {
            return result;
        }
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }

        // Translate coordinates to a local centroid in double precision for numerical stability.
        glm::dvec3 centroid(0.0);
        for (const glm::dvec3& p : compact_pos) {
            centroid += p;
        }
        centroid /= static_cast<double>(compact_pos.size());
        for (glm::dvec3& p : compact_pos) {
            p -= centroid;
        }

        // Without an explicit texel size, fall back to the density that fills a single page.
        const double tpu = (requested_tpu > 0.0)
                               ? requested_tpu
                               : std::sqrt(
                                     (0.55 * static_cast<double>(max_page_size) * static_cast<double>(max_page_size)) /
                                     std::max(total_surface_area, 1e-12));

        std::vector<glm::dvec3> chart_pos = compact_pos;
        smooth_for_charting(compact_faces, chart_pos);

        auto to_float_positions = [](const std::vector<glm::dvec3>& src) {
            std::vector<float> out(src.size() * 3u);
            for (std::size_t i = 0u; i < src.size(); ++i) {
                out[i * 3u + 0u] = static_cast<float>(src[i].x);
                out[i * 3u + 1u] = static_cast<float>(src[i].y);
                out[i * 3u + 2u] = static_cast<float>(src[i].z);
            }
            return out;
        };
        const std::vector<float> chart_positions = to_float_positions(chart_pos);
        std::vector<std::uint32_t> indices(compact_faces.size() * 3u);
        for (std::size_t i = 0u; i < compact_faces.size(); ++i) {
            indices[i * 3u + 0u] = compact_faces[i].x;
            indices[i * 3u + 1u] = compact_faces[i].y;
            indices[i * 3u + 2u] = compact_faces[i].z;
        }

        double chart_seconds = 0.0;
        double pack_seconds = 0.0;
        std::unique_ptr<xatlas::Atlas, AtlasDeleter> atlas;
        auto build_atlas = [&](const std::vector<float>& pos_data,
                               const xatlas::ChartOptions& chart_options) -> std::expected<void, std::string> {
            atlas.reset(xatlas::Create());
            if (!atlas) {
                return std::unexpected("xatlas: could not create atlas");
            }
            xatlas::SetProgressCallback(atlas.get(), keep_going, &stop);

            xatlas::MeshDecl decl;
            decl.vertexPositionData = pos_data.data();
            decl.vertexPositionStride = static_cast<std::uint32_t>(sizeof(float) * 3u);
            decl.vertexCount = static_cast<std::uint32_t>(compact_pos.size());
            decl.indexData = indices.data();
            decl.indexCount = static_cast<std::uint32_t>(indices.size());
            decl.indexFormat = xatlas::IndexFormat::UInt32;
            if (const xatlas::AddMeshError add_error = xatlas::AddMesh(atlas.get(), decl, 1u);
                add_error != xatlas::AddMeshError::Success) {
                return std::unexpected(std::format(
                    "xatlas: could not add mesh: {}", xatlas::StringForEnum(add_error)));
            }

            const auto t_chart_start = std::chrono::steady_clock::now();
            xatlas::ComputeCharts(atlas.get(), chart_options);
            chart_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_chart_start).count();
            if (stop.stop_requested()) {
                return std::unexpected("UV unwrap cancelled");
            }

            const auto t_pack_start = std::chrono::steady_clock::now();
            xatlas::PackOptions pack;
            pack.texelsPerUnit = static_cast<float>(tpu);
            pack.resolution = static_cast<std::uint32_t>(max_page_size);
            pack.padding = static_cast<std::uint32_t>(padding);
            pack.bilinear = true;
            // 4x4 chart alignment cuts the number of candidate placements, which dominates packing
            // time on the thousands of small charts a reconstructed surface produces.
            pack.blockAlign = true;
            xatlas::PackCharts(atlas.get(), pack);
            pack_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_pack_start).count();
            if (stop.stop_requested()) {
                return std::unexpected("UV unwrap cancelled");
            }
            return {};
        };

        // Photogrammetry surfaces tolerate more chart growth than the game-art default (maxCost 2):
        // larger charts mean fewer seams and far fewer packing placements per node.
        xatlas::ChartOptions chart_options;
        chart_options.maxCost = 4.0f;
        if (auto built = build_atlas(chart_positions, chart_options); !built) {
            return std::unexpected(built.error());
        }
        if (atlas->atlasCount == 0u) {
            // A handful of HLOD nodes reduce to slivers that charting cannot segment; retry on the
            // unsmoothed positions with the stock weights before giving up on the node's texture.
            LOG_WARN("Mesh: UV unwrap of {} faces produced no charts, retrying on raw positions",
                     compact_faces.size());
            if (auto built = build_atlas(to_float_positions(compact_pos), xatlas::ChartOptions{}); !built) {
                return std::unexpected(built.error());
            }
        }

        const std::uint32_t page_count = atlas->atlasCount;
        const int base_dim = static_cast<int>(atlas->width);
        if (page_count == 0u) {
            // Nothing charted: keep the node's geometry untextured rather than aborting the export.
            LOG_WARN("Mesh: UV unwrap of {} faces produced no atlas pages; the node will be untextured",
                     compact_faces.size());
            return result;
        }
        if (atlas->meshCount != 1u || base_dim <= 0 || atlas->height != atlas->width) {
            return std::unexpected(std::format(
                "xatlas: packing produced {} pages of {}x{}", page_count, atlas->width, atlas->height));
        }
        const xatlas::Mesh& out = atlas->meshes[0];
        if (out.vertexCount == 0u || out.indexCount < 3u) {
            return result;
        }

        // Tight per-page power-of-two shrinking keeps sparse nodes from paying for an empty page.
        const double kNone = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> page_min_u(page_count, kNone);
        std::vector<double> page_min_v(page_count, kNone);
        std::vector<double> page_max_u(page_count, kNone);
        std::vector<double> page_max_v(page_count, kNone);
        for (std::uint32_t v = 0u; v < out.vertexCount; ++v) {
            const xatlas::Vertex& vert = out.vertexArray[v];
            if (vert.atlasIndex < 0 || static_cast<std::uint32_t>(vert.atlasIndex) >= page_count) {
                continue;
            }
            const std::size_t p = static_cast<std::size_t>(vert.atlasIndex);
            const double u = static_cast<double>(vert.uv[0]);
            const double w = static_cast<double>(vert.uv[1]);
            page_min_u[p] = std::isnan(page_min_u[p]) ? u : std::min(page_min_u[p], u);
            page_max_u[p] = std::isnan(page_max_u[p]) ? u : std::max(page_max_u[p], u);
            page_min_v[p] = std::isnan(page_min_v[p]) ? w : std::min(page_min_v[p], w);
            page_max_v[p] = std::isnan(page_max_v[p]) ? w : std::max(page_max_v[p], w);
        }

        result.page_sizes.assign(page_count, base_dim);
        std::vector<double> page_off_u(page_count, 0.0);
        std::vector<double> page_off_v(page_count, 0.0);
        std::vector<double> page_inv_dim(page_count, 1.0 / static_cast<double>(base_dim));
        for (std::size_t p = 0u; p < page_count; ++p) {
            if (std::isnan(page_min_u[p])) {
                continue;
            }
            const double extent = std::max(page_max_u[p] - page_min_u[p], page_max_v[p] - page_min_v[p]);
            const int side = page_side_for(extent, padding, max_page_size);
            result.page_sizes[p] = side;
            page_off_u[p] = page_min_u[p] - (static_cast<double>(padding) + kPageEdgeMargin);
            page_off_v[p] = page_min_v[p] - (static_cast<double>(padding) + kPageEdgeMargin);
            page_inv_dim[p] = 1.0 / static_cast<double>(side);
        }

        // Emit the seam-split mesh with UVs normalized per page into (0, 1).
        TriangleMesh& dst = result.mesh;
        dst.vertices.resize(out.vertexCount);
        dst.uvs.resize(out.vertexCount);
        if (has_normals) {
            dst.normals.resize(out.vertexCount);
        }
        if (has_colors) {
            dst.colors.resize(out.vertexCount);
        }
        dst.faces.reserve(out.indexCount / 3u);
        dst.face_page.reserve(out.indexCount / 3u);

        for (std::uint32_t v = 0u; v < out.vertexCount; ++v) {
            const xatlas::Vertex& vert = out.vertexArray[v];
            if (vert.xref >= compact_pos.size()) {
                return std::unexpected(std::format(
                    "xatlas: output vertex {} references vertex {} of {}",
                    v, vert.xref, compact_pos.size()));
            }
            const std::uint32_t orig_idx = compact_to_orig[vert.xref];
            dst.vertices[v] = input.vertices[orig_idx];
            if (has_normals) {
                dst.normals[v] = input.normals[orig_idx];
            }
            if (has_colors) {
                dst.colors[v] = input.colors[orig_idx];
            }

            const std::size_t p = (vert.atlasIndex >= 0 &&
                                   static_cast<std::uint32_t>(vert.atlasIndex) < page_count)
                                      ? static_cast<std::size_t>(vert.atlasIndex)
                                      : 0u;
            const double u = (static_cast<double>(vert.uv[0]) - page_off_u[p]) * page_inv_dim[p];
            const double w = (static_cast<double>(vert.uv[1]) - page_off_v[p]) * page_inv_dim[p];
            dst.uvs[v] = {
                std::clamp(static_cast<float>(u), 0.0f, 1.0f),
                std::clamp(static_cast<float>(w), 0.0f, 1.0f)};
        }

        for (std::uint32_t i = 0u; i + 2u < out.indexCount; i += 3u) {
            const std::uint32_t a = out.indexArray[i + 0u];
            const std::uint32_t b = out.indexArray[i + 1u];
            const std::uint32_t c = out.indexArray[i + 2u];
            if (a >= out.vertexCount || b >= out.vertexCount || c >= out.vertexCount) {
                return std::unexpected(std::format(
                    "xatlas: face {} names vertices {} {} {} of {}",
                    i / 3u, a, b, c, out.vertexCount));
            }
            const std::int32_t page = out.vertexArray[a].atlasIndex;
            // Faces without area are separated from the pages by xatlas; they carry no texture.
            if (page < 0 || out.vertexArray[b].atlasIndex != page || out.vertexArray[c].atlasIndex != page) {
                continue;
            }
            dst.faces.emplace_back(a, b, c);
            dst.face_page.push_back(page);
        }

        const double total_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_start).count();
        if (total_s >= 2.0) {
            LOG_DEBUG("Mesh: UV unwrap node ({} faces -> {} charts, {} pages): chart {:.2f}s, pack {:.2f}s",
                      compact_faces.size(), atlas->chartCount, page_count, chart_seconds, pack_seconds);
        }

        return result;
    }

    std::expected<std::vector<std::expected<UnwrapResult, std::string>>, std::string>
    unwrap_mesh_batch(
        const std::span<const UnwrapBatchItem> items,
        std::stop_token stop,
        const MeshProgressCallback& progress) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }
        std::vector<std::expected<UnwrapResult, std::string>> results(items.size());
        if (items.empty()) {
            if (progress) {
                progress({MeshStage::Unwrapping, 100.0f, "UV unwrap complete"});
            }
            return results;
        }

        // Longest-processing-time-first ordering minimizes single-core tail latency across TBB workers.
        std::vector<std::size_t> order(items.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](const std::size_t a, const std::size_t b) {
            const std::size_t fa = (items[a].mesh != nullptr) ? items[a].mesh->faces.size() : 0u;
            const std::size_t fb = (items[b].mesh != nullptr) ? items[b].mesh->faces.size() : 0u;
            return fa > fb;
        });

        if (progress) {
            progress({MeshStage::Unwrapping, 0.0f,
                      std::format("UV unwrapping 0/{}", items.size())});
        }

        std::atomic<std::size_t> completed{0u};
        std::mutex progress_mu;
        std::vector<double> node_secs(items.size(), 0.0);

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, order.size(), 1u),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t r = range.begin(); r < range.end(); ++r) {
                    const std::size_t i = order[r];
                    if (stop.stop_requested()) {
                        results[i] = std::unexpected("UV unwrap cancelled");
                        continue;
                    }
                    const UnwrapBatchItem& item = items[i];
                    if (item.mesh == nullptr) {
                        results[i] = std::unexpected(std::format(
                            "UV unwrap batch item {} has null mesh pointer", i));
                    } else {
                        const auto t0 = std::chrono::steady_clock::now();
                        results[i] = unwrap_mesh_uvs(
                            *item.mesh,
                            item.texel_size,
                            item.max_page_size,
                            item.padding,
                            stop);
                        node_secs[i] = std::chrono::duration<double>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count();
                    }
                    const std::size_t done = completed.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    if (progress && !stop.stop_requested()) {
                        std::lock_guard<std::mutex> lk(progress_mu);
                        const float pct = 100.0f * (static_cast<float>(done) / static_cast<float>(items.size()));
                        progress({MeshStage::Unwrapping, pct,
                                  std::format("UV unwrapping {}/{}", done, items.size())});
                    }
                }
            },
            tbb::simple_partitioner());

        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }

        const auto slowest_it = std::max_element(node_secs.begin(), node_secs.end());
        if (slowest_it != node_secs.end() && *slowest_it >= 1.0) {
            const std::size_t idx = static_cast<std::size_t>(std::distance(node_secs.begin(), slowest_it));
            const std::size_t faces = (items[idx].mesh != nullptr) ? items[idx].mesh->faces.size() : 0u;
            const std::size_t pages = results[idx] ? results[idx]->page_sizes.size() : 0u;
            LOG_INFO("Mesh: slowest UV unwrap node #{} ({} faces -> {} pages) took {:.2f}s",
                     idx, faces, pages, *slowest_it);
        }

        if (progress) {
            progress({MeshStage::Unwrapping, 100.0f, "UV unwrap complete"});
        }
        return results;
    }

} // namespace geosun::splat::mesh
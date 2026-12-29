/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/cuda/view_project.cuh"
#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace geosun::splat::core {
    class Camera;
} // namespace geosun::splat::core

namespace geosun::splat::mesh {

    // Per-face adaptive texel density derived purely from the measured ground sample
    // distance (GSD) of each surface patch. Every bound is expressed as a multiple of the
    // caller-supplied base texel (T_eff), so no absolute meter value is ever hard-coded:
    //   GSD < 0.7 * T_eff -> texel = clamp(1.5 * GSD, 0.5 * T_eff, T_eff)
    //   GSD >       T_eff -> texel = clamp(1.0 * GSD,       T_eff, 4.0 * T_eff)
    //   otherwise         -> texel = T_eff
    struct TexelDensityOptions {
        float base_texel_size = 0.0f; // T_eff for this node (m / texel); must be > 0
        float budget_ratio = 1.25f;   // allowed atlas pixel-area multiplier over the uniform baseline
        // Coarsening is opt-in: with `allow_coarsen == false` no face ever gets a texel larger
        // than the uniform baseline, so enabling the adaptive path can never soften a surface
        // relative to the previous flat texel.
        bool allow_coarsen = false;
        bool use_photo_gradient = true;
        int preview_max_width = 384; // grayscale preview width used for edge-density ordering
        std::size_t max_cameras_per_node = 24u;
    };

    struct TexelDensityStats {
        float median_gsd = 0.0f;
        float refined_area_fraction = 0.0f;      // share of surface area assigned texel < T_eff
        float relaxed_area_fraction = 0.0f;      // share of surface area actually coarsened
        float relax_candidate_area_fraction = 0.0f; // share that GSD says could be coarsened
        float pixel_budget_ratio = 1.0f;         // achieved pixel area / uniform-baseline pixel area
        float surface_area = 0.0f;               // total surface area (m^2) of the considered faces
        std::size_t visible_faces = 0u;
        std::size_t gradient_sampled_faces = 0u;
        std::size_t candidate_cameras = 0u;
    };

    struct FaceTexelDensity {
        // Per-face texel size in meters, aligned with `TriangleMesh::faces`.
        std::vector<float> texel;
        // Per-face |d(gray)/d(pixel)| / gsd in 1/m, 0 when no photo sample was available.
        std::vector<float> edge_density;
        TexelDensityStats stats;
    };

    // Lazily decoded, downscaled grayscale photo cache shared by every HLOD node so the
    // edge-density sampling never decodes the same photo twice in one export.
    class PhotoGradientCache {
    public:
        explicit PhotoGradientCache(int preview_max_width = 384);
        ~PhotoGradientCache();
        PhotoGradientCache(const PhotoGradientCache&) = delete;
        PhotoGradientCache& operator=(const PhotoGradientCache&) = delete;

        struct GrayPreview {
            const std::uint8_t* gray = nullptr;
            int width = 0;
            int height = 0;
            [[nodiscard]] bool valid() const noexcept {
                return gray != nullptr && width > 0 && height > 0;
            }
        };

        [[nodiscard]] GrayPreview get(const core::Camera& camera);
        [[nodiscard]] int preview_max_width() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Per-export camera scratch shared by every HLOD node: native-resolution projection
    // descriptors plus (optionally) pre-scaled preview descriptors for gradient sampling.
    struct TexelDensityContext {
        struct View {
            MeshCameraView native;
            MeshCameraView preview;
            glm::dvec3 center{0.0};
            const core::Camera* camera = nullptr;
        };
        std::vector<View> views;
        std::shared_ptr<PhotoGradientCache> gradients;
    };

    // Converts `cameras` into reusable projection descriptors. `preview_max_width <= 0` or
    // `use_photo_gradient == false` skips preview descriptors and the gradient cache.
    [[nodiscard]] std::expected<TexelDensityContext, std::string> build_texel_density_context(
        const std::vector<std::shared_ptr<core::Camera>>& cameras,
        int preview_max_width,
        bool use_photo_gradient,
        std::stop_token stop = {});

    // Computes per-face texel sizes for `mesh` (world ENU coordinates) by picking, per face,
    // the camera with the smallest incidence-corrected ground sample distance, then applying
    // the GSD-driven texel window under a global pixel-area budget
    // (`budget_ratio` x uniform baseline, relaxed regions release budget first and the
    // remaining candidates are allocated by descending photo edge density).
    [[nodiscard]] std::expected<FaceTexelDensity, std::string> compute_face_texel_density(
        const TriangleMesh& mesh,
        const TexelDensityContext& context,
        const glm::dvec3& region_center,
        double region_radius,
        const TexelDensityOptions& options,
        std::stop_token stop = {});

} // namespace geosun::splat::mesh
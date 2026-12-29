/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/mesh_types.hpp"

#include <cstddef>
#include <expected>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace geosun::splat::mesh {

    struct UnwrapResult {
        TriangleMesh mesh;
        // Square pixel resolution of each atlas page; output UVs are normalized to [0, 1] by this size.
        std::vector<int> page_sizes;
        std::size_t dropped_degenerate_faces = 0;
    };

    struct UnwrapBatchItem {
        const TriangleMesh* mesh = nullptr;
        float texel_size = 0.0f;
        int max_page_size = 2048;
        int padding = 8;
        // Optional per-face texel size in meters, aligned with `mesh->faces`. When set, every
        // chart uses the area-weighted median of its own faces instead of the flat `texel_size`.
        const std::vector<float>* face_texel = nullptr;
    };

    // Unwraps a single mesh using fast normal-clustered planar projection with exact 2D overlap
    // elimination, minimum-area oriented bounding boxes, and multi-page Skyline-BL packing.
    // Faces with out-of-range/repeated indices, non-finite coordinates, or near-zero area are dropped
    // prior to charting and counted in `dropped_degenerate_faces`.
    // Vertex normals and colors are preserved across chart seam splits.
    // `face_texel`, when non-empty, must match `input.faces.size()` and drives per-chart texel
    // density (area-weighted median per chart); `texel_size` then only pins the chart splitting
    // limit and is used for faces whose entry is <= 0.
    [[nodiscard]] std::expected<UnwrapResult, std::string> unwrap_mesh_uvs(
        const TriangleMesh& input,
        float texel_size,
        int max_page_size,
        int padding = 8,
        std::stop_token stop = {},
        std::span<const float> face_texel = {});

    // Unwraps independent meshes in parallel via TBB.
    [[nodiscard]] std::expected<std::vector<std::expected<UnwrapResult, std::string>>, std::string>
    unwrap_mesh_batch(
        std::span<const UnwrapBatchItem> items,
        std::stop_token stop = {},
        const MeshProgressCallback& progress = {});

} // namespace geosun::splat::mesh

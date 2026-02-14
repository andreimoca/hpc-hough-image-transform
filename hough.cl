__kernel void hough_transform(__global unsigned char* edges,
                              __global int* accumulator,
                              int width,
                              int height,
                              int max_rho,
                              int theta_bins) {
    int x = get_global_id(0);
    int y = get_global_id(1);

    if (x >= width || y >= height) return;

    // Check if edge
    if (edges[y * width + x] > 0) {
        float rad_step = 3.14159265359f / 180.0f;
        int accum_height = 2 * max_rho + 1;

        for (int t = 0; t < theta_bins; ++t) {
            float theta = t * rad_step;
            float rho = x * cos(theta) + y * sin(theta);
            int rho_idx = (int)round(rho) + max_rho;

            if (rho_idx >= 0 && rho_idx < accum_height) {
                // Atomic increment to avoid race conditions
                atomic_add(&accumulator[rho_idx * theta_bins + t], 1);
            }
        }
    }
}

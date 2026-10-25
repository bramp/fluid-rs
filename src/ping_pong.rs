//! GPU texture wrappers and double-buffered ("ping-pong") texture pairs.
//!
//! Why do fluid simulators need ping-pong textures?
//! In GPU compute shaders, hundreds of workgroups execute concurrently across the grid.
//! If a shader reads neighboring texels (e.g. during advection or Jacobi pressure iteration)
//! from the *same* texture it is currently writing to, a data race (read-after-write hazard)
//! occurs. WebGPU strictly forbids binding the same texture as both sampled input (`texture_2d`)
//! and storage output (`texture_storage_2d<..., write>`) in a single dispatch.
//!
//! [`PingPongTexture`] solves this by maintaining two identical textures (`read` and `write`).
//! Each compute pass reads from `read`, writes the updated field into `write`, and then calls
//! [`PingPongTexture::swap`] on the CPU (an $O(1)$ pointer swap) so `write` becomes `read`
//! for the next pass.

/// A single 3D (or 2D when `depth == 1`) GPU texture paired with its [`wgpu::TextureView`] and dimensions.
pub struct GpuTexture {
    /// Underlying GPU texture allocation (`TextureDimension::D3`).
    pub texture: wgpu::Texture,
    /// View handle (`TextureViewDimension::D3`) used when binding this texture to a [`wgpu::BindGroup`].
    pub view: wgpu::TextureView,
    /// Grid width in texels (X axis).
    pub width: u32,
    /// Grid height in texels (Y axis).
    pub height: u32,
    /// Grid depth in texels (Z axis; `1` in 2D Classic mode, `> 1` in 3D Volumetric mode).
    pub depth: u32,
}

impl GpuTexture {
    /// Allocates a 3D GPU texture (`depth >= 1`) configured for both compute storage writes and shader sampling.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        depth: u32,
        format: wgpu::TextureFormat,
        label: &str,
    ) -> Self {
        let depth = depth.max(1);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: depth,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D3),
            ..Default::default()
        });
        Self {
            texture,
            view,
            width,
            height,
            depth,
        }
    }

    /// Zeroes out this texture on the GPU using `queue.write_texture`.
    pub fn clear(&self, queue: &wgpu::Queue, bytes_per_pixel: u32) {
        let zero_data =
            vec![0u8; (self.width * self.height * self.depth * bytes_per_pixel) as usize];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zero_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * bytes_per_pixel),
                rows_per_image: Some(self.height),
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: self.depth,
            },
        );
    }
}

/// A pair of identical [`GpuTexture`]s (`read` and `write`) for hazard-free iterative compute passes.
pub struct PingPongTexture {
    /// Source texture bound as read-only (`texture_3d<f32>`) in the current compute pass.
    pub read: GpuTexture,
    /// Destination texture bound as write-only (`texture_storage_3d<..., write>`) in the current compute pass.
    pub write: GpuTexture,
    /// Grid width in texels (X axis).
    pub width: u32,
    /// Grid height in texels (Y axis).
    pub height: u32,
    /// Grid depth in texels (Z axis; `1` in 2D mode, `> 1` in 3D mode).
    pub depth: u32,
}

impl PingPongTexture {
    /// Allocates two GPU textures (`{label}_a` and `{label}_b`) with identical 3D dimensions and `format`.
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        depth: u32,
        format: wgpu::TextureFormat,
        label: &str,
    ) -> Self {
        let depth = depth.max(1);
        let read = GpuTexture::new(device, width, height, depth, format, &format!("{label}_a"));
        let write = GpuTexture::new(device, width, height, depth, format, &format!("{label}_b"));
        Self {
            read,
            write,
            width,
            height,
            depth,
        }
    }

    /// Swaps the `read` and `write` texture handles in $O(1)$ time on the CPU.
    ///
    /// Call this immediately after recording a compute pass that writes into `self.write`
    /// so subsequent passes read the newly computed values from `self.read`.
    pub fn swap(&mut self) {
        std::mem::swap(&mut self.read, &mut self.write);
    }

    /// Zeroes out both the `read` and `write` textures on the GPU.
    pub fn clear(&self, queue: &wgpu::Queue, bytes_per_pixel: u32) {
        self.read.clear(queue, bytes_per_pixel);
        self.write.clear(queue, bytes_per_pixel);
    }
}

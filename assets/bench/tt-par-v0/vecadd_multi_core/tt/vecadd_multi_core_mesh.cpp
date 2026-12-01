// Written for LASSI-DF tt-par-v0 (OQ-134); runs the unmodified upstream vecadd_multi_core kernels from tt-metal 5280a9cf on a mesh.
//
// The mesh version of vecadd_multi_core.cpp beside it, a reference-only program that no suite manifest lists. Adds
// two bf16 vectors element by element, c = a + b, over the devices of a mesh: the tiles are shared out first
// over the N devices of a 1 x N mesh, device j taking the j-th run of T / N consecutive tiles (T tiles in all), and
// then, on every device, over that device's compute grid exactly as the single-device reference shares them out.
// Each device holds three DRAM buffers of T / N tile pages; the host writes device j's run of a and of b into that
// device's own pages, one MeshWorkload runs the same per-device multi-core program on every device of the mesh, the
// host reads each device's sums back, places them at that device's offset, widens each bf16 sum to f32, and writes
// the whole vector in exactly the format the single-device reference writes, so the same binary_io check judges it
// against the C++ program.
//
// Usage: vecadd_multi_core_mesh <a> <b> <c> [devices]
//   a, b     lassi_io input files, each a bf16 array; both hold the same number of elements, a nonzero multiple of
//            1024 (one 32 x 32 tile)
//   c        the lassi_io output file: an f32 array named "c" with a's shape
//   devices  N, the mesh's device count, a decimal integer from 1 to 16 (default 2, the two chips of one n300 card);
//            the tile count must divide evenly over the devices. The sandboxed tt_silicon executor gives a program
//            only the environment it sets itself, so the count comes from the command line alone.
//
// Device settings, per device, are the single-device reference's: three circular buffers of four tiles each (c_0
// and c_1 in, c_2 out), all Float16_b, on every working core; the reader on RISCV_0 with compile args [c_0, c_1, a's
// TensorAccessorArgs, b's TensorAccessorArgs] and named compile args c_0 and c_1; the writer on RISCV_1 with compile
// args [c_2, c's TensorAccessorArgs]; the compute kernel with math fidelity HiFi4, math_approx_mode false, compile
// args [c_0, c_1, c_2], and named compile args c_0, c_1, and c_2. No other ComputeConfig field is set, so
// fp32_dest_acc_en stays off and unpack_to_dest_mode stays empty. Each working core's runtime args are, for the
// reader, a's and b's addresses, its tile count, and its first tile within its device's run; for the writer, c's
// address, its tile count, and its first tile; for the compute kernel, its tile count and its first tile.
//
// Mesh settings: the mesh is opened with MeshDevice::create and a MeshDeviceConfig of shape 1 x N. The buffers are
// allocated with ReplicatedBufferConfig, as the single-device reference allocates them, so each buffer lies at one
// address on every device and one program, with the same runtime args, serves every device. The work is split over
// the smallest compute grid of the mesh's devices (the narrowest width and the shortest height), so the same
// program fits every device even if their harvested grids differ. Each device's run is written with WriteShard and
// read back with ReadShard at the device's mesh coordinate (0, j).
// A tt-metal error is an exception that ends the program through std::terminate.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/base_types.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/mesh_config.hpp>
#include <tt-metalium/mesh_coord.hpp>
#include <tt-metalium/mesh_device.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>

#include "lassi_io.h"

using namespace tt;
using namespace tt::tt_metal;

namespace {

// A tile is 32 x 32 elements; every element on the device is a 2-byte bf16, so a tile page takes 2048 bytes.
constexpr uint64_t kTileElements = 32u * 32u;
constexpr uint32_t kTileBytes = static_cast<uint32_t>(kTileElements * sizeof(uint16_t));
// Four tiles per circular buffer, as upstream sizes them, so a producer can run ahead of its consumer.
constexpr uint32_t kTilesPerCb = 4u;
// The mesh's device count without a fourth argument: both chips of one n300 card.
constexpr uint32_t kDefaultDevices = 2u;
// The most devices a mesh here may hold: eight n300 cards of two chips each.
constexpr uint32_t kMaxDevices = 16u;

// The upstream kernels, at the paths the build places them, relative to the working directory.
constexpr const char* kReaderKernel = "vecadd_multi_core/kernels/interleaved_tile_read_multi_core.cpp";
constexpr const char* kWriterKernel = "vecadd_multi_core/kernels/tile_write_multi_core.cpp";
constexpr const char* kComputeKernel = "vecadd_multi_core/kernels/add_multi_core.cpp";

using BufferPtr = std::shared_ptr<distributed::MeshBuffer>;

struct KernelIds {
    KernelHandle reader;
    KernelHandle writer;
    KernelHandle compute;
};

// The f32 value of a bf16 bit pattern: the pattern is the upper half of that f32.
float widen_bf16(uint16_t bits) {
    const uint32_t word = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &word, sizeof value);
    return value;
}

// Return the mesh's device count, kDefaultDevices without a fourth argument, or 0 after saying on stderr why the
// fourth argument cannot be one: it must be a decimal integer from 1 to kMaxDevices.
uint32_t device_count(int argc, char** argv) {
    if (argc == 4) {
        return kDefaultDevices;
    }
    const std::string text = argv[4];
    const bool digits = !text.empty() && text.size() <= 2u && text.find_first_not_of("0123456789") == std::string::npos;
    const unsigned long value = digits ? std::stoul(text) : 0ul;
    if (value < 1u || value > kMaxDevices) {
        std::fprintf(stderr, "vecadd_multi_core_mesh: devices must be a whole number from 1 to %u\n", kMaxDevices);
        return 0;
    }
    return static_cast<uint32_t>(value);
}

// Return how many tiles a and b hold, or 0 after saying on stderr why they cannot be added over `devices` devices.
uint32_t tile_count(const lassi_io_array& a, const lassi_io_array& b, uint32_t devices) {
    if (a.dtype != LASSI_IO_BF16 || b.dtype != LASSI_IO_BF16 || a.count != b.count) {
        std::fprintf(stderr, "vecadd_multi_core_mesh: a and b must be bf16 arrays with one element count\n");
        return 0;
    }
    if (a.count == 0u || a.count % kTileElements != 0u || a.count / kTileElements > UINT32_MAX / kTileBytes) {
        std::fprintf(stderr,
                     "vecadd_multi_core_mesh: the element count must be a nonzero multiple of 1024 that fits one "
                     "DRAM buffer\n");
        return 0;
    }
    if ((a.count / kTileElements) % devices != 0u) {
        std::fprintf(stderr, "vecadd_multi_core_mesh: the tile count must divide evenly over the %u devices\n",
                     devices);
        return 0;
    }
    return static_cast<uint32_t>(a.count / kTileElements);
}

// Create a DRAM buffer of `tiles` tiles, one tile per page, at one address on every device of the mesh.
BufferPtr dram_buffer(distributed::MeshDevice& mesh, uint32_t tiles) {
    distributed::DeviceLocalBufferConfig local{.page_size = kTileBytes, .buffer_type = BufferType::DRAM};
    distributed::ReplicatedBufferConfig whole{.size = static_cast<uint64_t>(kTileBytes) * tiles};
    return distributed::MeshBuffer::create(whole, local, &mesh);
}

// Write device j's run of `host`, `shard_elements` elements from j * shard_elements on, into that device's pages of
// `buf`, for every device of the 1 x `devices` mesh; each write ends before the next starts.
void write_shards(
    distributed::MeshCommandQueue& cq, const BufferPtr& buf, const std::vector<uint16_t>& host, uint32_t devices,
    uint64_t shard_elements) {
    for (uint32_t j = 0; j < devices; ++j) {
        const auto first = host.begin() + static_cast<std::ptrdiff_t>(j * shard_elements);
        std::vector<uint16_t> shard(first, first + static_cast<std::ptrdiff_t>(shard_elements));
        distributed::WriteShard(cq, buf, shard, distributed::MeshCoordinate(0, j), true);
    }
}

// Return the compute grid every device of the mesh has: the narrowest width and the shortest height over its
// devices, so one program's core ranges fit each device.
CoreCoord common_grid(distributed::MeshDevice& mesh) {
    const std::vector<IDevice*> chips = mesh.get_devices();
    CoreCoord grid = chips.front()->compute_with_storage_grid_size();
    for (IDevice* chip : chips) {
        const CoreCoord own = chip->compute_with_storage_grid_size();
        grid = CoreCoord(std::min(grid.x, own.x), std::min(grid.y, own.y));
    }
    return grid;
}

// Create the circular buffers and the three kernels on `cores`, with the compile-time args each kernel reads.
KernelIds create_kernels(
    Program& program, const CoreRangeSet& cores, const BufferPtr& a_buf, const BufferPtr& b_buf,
    const BufferPtr& c_buf) {
    for (const CBIndex index : {CBIndex::c_0, CBIndex::c_1, CBIndex::c_2}) {
        CreateCircularBuffer(
            program, cores,
            CircularBufferConfig(kTilesPerCb * kTileBytes, {{index, DataFormat::Float16_b}})
                .set_page_size(index, kTileBytes));
    }
    const uint32_t in0 = static_cast<uint32_t>(CBIndex::c_0);
    const uint32_t in1 = static_cast<uint32_t>(CBIndex::c_1);
    const uint32_t out0 = static_cast<uint32_t>(CBIndex::c_2);
    // The reader takes its first slot by index 0 and its second by the name "c_1"; a's accessor args start at
    // index 2 and b's follow them.
    std::vector<uint32_t> reader_args = {in0, in1};
    TensorAccessorArgs(*a_buf).append_to(reader_args);
    TensorAccessorArgs(*b_buf).append_to(reader_args);
    const std::unordered_map<std::string, uint32_t> reader_names = {{"c_0", in0}, {"c_1", in1}};
    // The writer takes its slot by index 0; c's accessor args start at index 1.
    std::vector<uint32_t> writer_args = {out0};
    TensorAccessorArgs(*c_buf).append_to(writer_args);
    // The compute kernel takes its slots by index 0, by the name "c_1", and by index 2.
    const std::vector<uint32_t> compute_args = {in0, in1, out0};
    const std::unordered_map<std::string, uint32_t> compute_names = {{"c_0", in0}, {"c_1", in1}, {"c_2", out0}};
    KernelIds ids{};
    ids.reader = CreateKernel(
        program, kReaderKernel, cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_0,
            .noc = NOC::RISCV_0_default,
            .compile_args = reader_args,
            .named_compile_args = reader_names});
    ids.writer = CreateKernel(
        program, kWriterKernel, cores,
        DataMovementConfig{
            .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = writer_args});
    ids.compute = CreateKernel(
        program, kComputeKernel, cores,
        ComputeConfig{
            .math_fidelity = MathFidelity::HiFi4,
            .math_approx_mode = false,
            .compile_args = compute_args,
            .named_compile_args = compute_names});
    return ids;
}

// Build one device's program: split that device's n_tiles tiles over `grid` in row-major core order, as the
// single-device reference does, create the circular buffers and kernels on the working cores, and give each core
// its runtime args. Cores are walked group 1 then group 2, range by range and core by core, and each takes the next
// `per_core` tiles from `first_tile` on, so every tile of the device's run goes to exactly one core.
Program make_program(
    const CoreCoord& grid, const BufferPtr& a_buf, const BufferPtr& b_buf, const BufferPtr& c_buf, uint32_t n_tiles) {
    const auto split = split_work_to_cores(grid, n_tiles, true);
    Program program = CreateProgram();
    const KernelIds ids = create_kernels(program, std::get<1>(split), a_buf, b_buf, c_buf);
    const uint32_t a_addr = static_cast<uint32_t>(a_buf->address());
    const uint32_t b_addr = static_cast<uint32_t>(b_buf->address());
    const uint32_t c_addr = static_cast<uint32_t>(c_buf->address());
    const std::pair<const CoreRangeSet*, uint32_t> groups[2] = {
        {&std::get<2>(split), std::get<4>(split)}, {&std::get<3>(split), std::get<5>(split)}};
    uint32_t first_tile = 0;
    for (const auto& group : groups) {
        const uint32_t per_core = group.second;
        for (const CoreRange& range : group.first->ranges()) {
            for (const CoreCoord& core : range) {
                SetRuntimeArgs(program, ids.reader, core, {a_addr, b_addr, per_core, first_tile});
                SetRuntimeArgs(program, ids.writer, core, {c_addr, per_core, first_tile});
                SetRuntimeArgs(program, ids.compute, core, {per_core, first_tile});
                first_tile += per_core;
            }
        }
    }
    return program;
}

}  // namespace

// Over 60 lines: the device reads and output conversion stay in main's own body, as PHASE-NOTES' P4.13 guard hint
// asks.
int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::fprintf(stderr, "usage: vecadd_multi_core_mesh <a> <b> <c> [devices]\n");
        return 2;
    }
    const uint32_t devices = device_count(argc, argv);
    if (devices == 0u) {
        return 2;
    }
    lassi_io_array a = {};
    lassi_io_array b = {};
    if (lassi_io_read(argv[1], &a) != 0 || lassi_io_read(argv[2], &b) != 0) {
        lassi_io_free(&a);
        lassi_io_free(&b);
        return 1;
    }
    const uint32_t n_tiles = tile_count(a, b, devices);
    if (n_tiles == 0u) {
        lassi_io_free(&a);
        lassi_io_free(&b);
        return 1;
    }
    // Each device's run: T / N tiles, the same count on every device, so one program serves them all.
    const uint32_t tiles_per_device = n_tiles / devices;
    const uint64_t shard_elements = static_cast<uint64_t>(tiles_per_device) * kTileElements;

    // Host copies of the inputs in the device's element format, bf16, which the files already hold.
    std::vector<uint16_t> a_host(a.count);
    std::vector<uint16_t> b_host(b.count);
    std::memcpy(a_host.data(), a.data, a.nbytes);
    std::memcpy(b_host.data(), b.data, b.nbytes);

    std::shared_ptr<distributed::MeshDevice> mesh =
        distributed::MeshDevice::create(distributed::MeshDeviceConfig(distributed::MeshShape(1, devices)));
    distributed::MeshCommandQueue& cq = mesh->mesh_command_queue();
    // Three DRAM buffers of one device's run on every device: the two inputs and the result, its own buffer.
    BufferPtr a_buf = dram_buffer(*mesh, tiles_per_device);
    BufferPtr b_buf = dram_buffer(*mesh, tiles_per_device);
    BufferPtr c_buf = dram_buffer(*mesh, tiles_per_device);
    write_shards(cq, a_buf, a_host, devices, shard_elements);
    write_shards(cq, b_buf, b_host, devices, shard_elements);

    // One program, the same on every device of the mesh.
    distributed::MeshWorkload workload;
    Program program = make_program(common_grid(*mesh), a_buf, b_buf, c_buf, tiles_per_device);
    workload.add_program(distributed::MeshCoordinateRange(mesh->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, false);
    distributed::Finish(cq);

    // Read each device's sums back from c's own buffer into a fresh vector, which the read sizes to one device's
    // buffer, and place them at that device's offset.
    std::vector<uint16_t> c_device(a.count);
    bool complete = true;
    for (uint32_t j = 0; j < devices && complete; ++j) {
        std::vector<uint16_t> part;
        distributed::ReadShard(cq, part, c_buf, distributed::MeshCoordinate(0, j), true);
        complete = part.size() == shard_elements;
        if (complete) {
            std::copy(part.begin(), part.end(), c_device.begin() + static_cast<std::ptrdiff_t>(j * shard_elements));
        }
    }
    const bool closed = mesh->close();

    int status = 1;
    if (!closed) {
        std::fprintf(stderr, "vecadd_multi_core_mesh: the mesh did not close cleanly\n");
    } else if (!complete) {
        std::fprintf(stderr, "vecadd_multi_core_mesh: a device returned a result of the wrong size\n");
    } else {
        // Widen each bf16 sum to f32 for the output file; the widening is exact.
        std::vector<float> c(a.count);
        for (uint64_t i = 0; i < a.count; ++i) {
            c[i] = widen_bf16(c_device[i]);
        }
        status = lassi_io_write(argv[3], "c", LASSI_IO_F32, a.rank, a.dims, c.data());
    }
    lassi_io_free(&a);
    lassi_io_free(&b);
    return status == 0 ? 0 : 1;
}

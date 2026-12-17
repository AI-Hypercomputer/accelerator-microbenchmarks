"""TPU v6e (Trillium) hardware specification."""

from accelerator_microbenchmarks.specs import schema

# See also spec in https://docs.cloud.google.com/tpu/docs/v6e
V6E_HARDWARE_SPEC = schema.HardwareSpec(
    name=schema.TpuVersion.V6E,
    topology_dimension=2,
    devices_per_chip=1,
    tflops=schema.TflopsSpec(
        peak_tflops_per_device={
            "bfloat16": 918.0,
            # Same peak as bfloat16: MXU multiplies take bfloat16 inputs and
            # accumulate in FP32, so a float32 matmul at JAX's default
            # precision is one bfloat16 pass (see docs/BENCHMARKS.md).
            # https://docs.cloud.google.com/tpu/docs/system-architecture-tpu-vm
            "float32": 918.0,
            "float8_e5m2": 918.0,
            "float8_e4m3fn": 918.0,
            "int8": 1836.0,
            "int4": 3672.0,
            "float4_e2m1fn": None,  # Not natively supported on v6e.
        }
    ),
    ici=schema.IciSpec(
        link_bandwidth_per_direction_gb_s=100.0,
        wraparound_rule=schema.WraparoundRule.PER_DIM_GE_16,
    ),
    # Host interface: PCIe Gen5 x8 per chip
    # (https://docs.cloud.google.com/tpu/docs/v6e), raw 32 GT/s x 8 lanes / 8.
    pcie=schema.PcieSpec(bandwidth_per_direction_gb_s=32.0),
    hbm=schema.HbmSpec(peak_bandwidth_gb_s=1638.4),
)

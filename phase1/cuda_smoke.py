"""Check CUDA through the installed driver independently of Isaac Lab."""
import ctypes as c

driver = c.CDLL("libcuda.so.1")
device = c.c_int()
context = c.c_void_p()
address = c.c_uint64()
result = (c.c_uint32 * 4)()


def checked(name, *args):
    status = getattr(driver, name)(*args)
    if status:
        raise RuntimeError(f"{name} returned CUDA error {status}")


checked("cuInit", c.c_uint(0))
checked("cuDeviceGet", c.byref(device), c.c_int(0))
checked("cuDevicePrimaryCtxRetain", c.byref(context), device)
try:
    checked("cuCtxSetCurrent", context)
    checked("cuMemAlloc_v2", c.byref(address), c.c_size_t(c.sizeof(result)))
    try:
        checked("cuMemsetD32_v2", address, c.c_uint(42), c.c_size_t(len(result)))
        checked("cuMemcpyDtoH_v2", result, address, c.c_size_t(c.sizeof(result)))
        if list(result) != [42] * 4:
            raise RuntimeError(f"Unexpected CUDA readback: {list(result)}")
        print(f"CUDA driver allocation, GPU fill and host readback passed: {list(result)}")
    finally:
        checked("cuMemFree_v2", address)
finally:
    checked("cuDevicePrimaryCtxRelease_v2", device)

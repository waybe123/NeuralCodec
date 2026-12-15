import torch
import psutil
import json
import platform
import time
from neuralcodec.api import benchmark

if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.manual_seed(42)
    start = time.perf_counter()
    result = benchmark()
    mem = psutil.Process().memory_info()
    print(
        json.dumps(
            dict(
                results=result,
                seconds=time.perf_counter() - start,
                python=platform.python_version(),
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                peak_process_bytes=getattr(mem, "peak_wset", None),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()
                if torch.cuda.is_available()
                else None,
            ),
            indent=2,
            allow_nan=False,
        )
    )

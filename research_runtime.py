"""Local process coordination and CPU settings shared by the training commands."""
from contextlib import contextmanager
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PRIORITIES = {'idle': 0x40, 'below_normal': 0x4000, 'normal': 0x20}


def limit_native_threads(count=2):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[name] = str(count)


def set_process_priority(priority):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), PRIORITIES[priority]):
            raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def workspace_lock(filename, occupied):
    with (ROOT / filename).open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise SystemExit(occupied) from error
        yield


def training_lock():
    return workspace_lock('.training.lock', 'Another workspace training process already owns the lock.')


def preview_lock():
    return workspace_lock('.research-preview.lock', '모델 재생 또는 평가가 이미 실행 중입니다.')

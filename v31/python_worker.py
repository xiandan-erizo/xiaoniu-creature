import ctypes as c
import errno, os, platform, resource as r, runpy, sys
from pathlib import Path

LIB=c.CDLL(None,use_errno=True); SEC=c.CDLL('libseccomp.so.2'); SYS=(444,445,446)
SAFE='read write readv writev close lseek pread64 pwrite64 fstat newfstatat statx getdents64 openat readlink readlinkat getcwd chdir fchdir fcntl access faccessat faccessat2 dup dup2 dup3 brk mmap munmap mprotect mremap madvise futex getrandom clock_gettime clock_nanosleep nanosleep gettimeofday rt_sigaction rt_sigprocmask rt_sigreturn sigaltstack getpid gettid getuid geteuid getgid getegid uname sched_getaffinity getrusage prlimit64 ftruncate unlink unlinkat rename renameat renameat2 mkdir mkdirat rmdir fsync fdatasync pipe pipe2 poll ppoll select pselect6 epoll_create1 epoll_ctl epoll_wait epoll_pwait exit exit_group'
class Rule(c.Structure):
    _pack_=1
    _fields_=[('access',c.c_uint64),('parent',c.c_int32)]

def ck(n):
    if n<0:raise OSError(c.get_errno(),'sandbox setup rejected')
    return n

def lock(scratch):
    if platform.machine()!='x86_64' or ck(LIB.syscall(SYS[0],0,0,1))<3:raise OSError('Landlock ABI 3 required')
    for key,n in [(r.RLIMIT_AS,2*1024**3),(r.RLIMIT_NPROC,32),(r.RLIMIT_CPU,14),(r.RLIMIT_FSIZE,128*1024),(r.RLIMIT_NOFILE,40),(r.RLIMIT_CORE,0)]:r.setrlimit(key,(n,n))
    mask=(1<<15)-1; abi=ck(LIB.syscall(SYS[0],0,0,1)); mask|=(1<<15) if abi>=5 else 0
    fs=c.c_uint64(mask); fd=ck(LIB.syscall(SYS[0],c.byref(fs),c.sizeof(fs),0)); ro=(1<<2)|(1<<3); rw=ro|sum(1<<n for n in (1,4,5,7,8,13,14))
    try:
        for p,access in [(Path(os.__file__).resolve().parent,ro),(scratch,rw)]:
            d=os.open(p,os.O_PATH|os.O_DIRECTORY|os.O_NOFOLLOW)
            try:ck(LIB.syscall(SYS[1],fd,1,c.byref(Rule(access,d)),0))
            finally:os.close(d)
        ck(LIB.prctl(38,1,0,0,0)); ck(LIB.syscall(SYS[2],fd,0))
    finally:os.close(fd)
    SEC.seccomp_init.argtypes=[c.c_uint32]; SEC.seccomp_init.restype=c.c_void_p
    SEC.seccomp_syscall_resolve_name.argtypes=[c.c_char_p]; SEC.seccomp_rule_add.argtypes=[c.c_void_p,c.c_uint32,c.c_int,c.c_uint]; SEC.seccomp_load.argtypes=[c.c_void_p]; SEC.seccomp_release.argtypes=[c.c_void_p]
    ctx=SEC.seccomp_init(0x00050000|errno.EPERM)
    if not ctx:raise OSError('seccomp initialization rejected')
    try:
        for n in SAFE.split():
            s=SEC.seccomp_syscall_resolve_name(n.encode());
            if s<0 or SEC.seccomp_rule_add(ctx,0x7fff0000,s,0)!=0:raise OSError('seccomp allowlist rejected')
        if SEC.seccomp_load(ctx)!=0:raise OSError('seccomp load rejected')
    finally:SEC.seccomp_release(ctx)

def main():
    scratch=Path(sys.argv[1]).resolve(strict=True); rel=sys.argv[2]; os.chdir(scratch); os.umask(0o077); sys.path.insert(0,str(scratch)); sys.dont_write_bytecode=True
    lock(scratch)
    if rel=='--test':
        import inspect
        candidates=sorted(scratch.glob('test_*.py'))[:24]; tests=0
        for f in candidates:
            namespace=runpy.run_path(str(f))
            for name,fn in namespace.items():
                if name.startswith('test_') and inspect.isfunction(fn) and not inspect.signature(fn).parameters:fn(); tests+=1; print('PASS',f.name,name)
        print(f'{tests} tests passed (simple zero-argument runner; no pytest plugins)'); return 0 if tests else 5
    runpy.run_path(rel,run_name='__main__'); return 0
if __name__=='__main__':sys.exit(main())

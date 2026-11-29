#include "bucket_write_file.h"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <fcntl.h>
#include <glog/logging.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mooncake {
namespace {
constexpr size_t alignment = 4096;
struct Writer {
    void* buffer = nullptr;
    size_t capacity = 0;
    ~Writer() { free(buffer); }
    bool reserve(size_t bytes) {
        if (bytes <= capacity) return true;
        void* next = nullptr;
        int rc = posix_memalign(&next, alignment, bytes);
        if (rc) {
            errno = rc;
            return false;
        }
        free(buffer);
        buffer = next;
        capacity = bytes;
        return true;
    }
};
thread_local Writer writer;

#ifdef USE_URING
bool async_write(int fd, size_t bytes) {
    int duplicate = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (duplicate < 0) return false;
    UringFile file("bucket write", duplicate, 32, true);
    file.SetDeleteOnWriteFail(false);
    auto result = file.write_aligned(writer.buffer, bytes, 0);
    if (!result || *result != bytes) {
        errno = EIO;
        return false;
    }
    return true;
}
#endif
}  // namespace

static ssize_t WriteBucketData(int fd, const iovec* iov, int count,
                               BucketWriteMode mode) {
    bool direct = mode != BucketWriteMode::Packed;
#ifdef USE_URING
    bool uring = mode == BucketWriteMode::Uring;
#endif
    size_t logical = 0;
    for (int i = 0; i < count; ++i) logical += iov[i].iov_len;
    size_t physical =
        direct ? (logical + alignment - 1) / alignment * alignment : logical;
    if (!writer.reserve(physical)) return -1;
    char* dest = static_cast<char*>(writer.buffer);
    for (int i = 0; i < count; ++i) {
        memcpy(dest, iov[i].iov_base, iov[i].iov_len);
        dest += iov[i].iov_len;
    }
    if (physical > logical) memset(dest, 0, physical - logical);
#ifdef USE_URING
    if (uring) {
        if (!async_write(fd, physical)) return -1;
    } else
#endif
    {
        size_t done = 0;
        while (done < physical) {
            ssize_t rc = pwrite(fd, static_cast<char*>(writer.buffer) + done,
                                physical - done, done);
            if (rc < 0 && errno == EINTR) continue;
            if (rc <= 0) {
                if (!rc) errno = EIO;
                return -1;
            }
            done += rc;
        }
    }
    // Preserve the exact logical file format for existing readers and recovery.
    if (physical != logical && ftruncate(fd, logical)) return -1;
    return logical;
}

tl::expected<size_t, ErrorCode> BucketWriteFile::vector_write(const iovec* iov,
                                                              int count,
                                                              off_t offset) {
    struct stat st{};
    if (offset != 0 || count <= 0 || !iov || fstat(fd_, &st) ||
        st.st_size != 0) {
        return make_error<size_t>(ErrorCode::FILE_WRITE_FAIL);
    }
    size_t total = 0;
    for (int i = 0; i < count; ++i) {
        if (iov[i].iov_len > static_cast<size_t>(SSIZE_MAX) - alignment - total)
            return make_error<size_t>(ErrorCode::FILE_WRITE_FAIL);
        total += iov[i].iov_len;
    }
    if (!total) return make_error<size_t>(ErrorCode::FILE_WRITE_FAIL);
    ssize_t result = WriteBucketData(fd_, iov, count, mode_);
    if (result < 0) {
        LOG(ERROR) << "Bucket write failed: " << filename_ << ": "
                   << strerror(errno);
        return make_error<size_t>(ErrorCode::FILE_WRITE_FAIL);
    }
    return static_cast<size_t>(result);
}
}  // namespace mooncake

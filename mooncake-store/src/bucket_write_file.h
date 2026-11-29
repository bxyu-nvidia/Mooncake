#pragma once

#include "file_interface.h"

namespace mooncake {
// A fresh bucket data file. Metadata files retain their original I/O path.
class BucketWriteFile : public PosixFile {
   public:
    BucketWriteFile(const std::string& path, int fd, BucketWriteMode mode)
        : PosixFile(path, fd), mode_(mode) {}

    tl::expected<size_t, ErrorCode> vector_write(const iovec* iov, int count,
                                                 off_t offset) override;

   private:
    BucketWriteMode mode_;
};
}  // namespace mooncake

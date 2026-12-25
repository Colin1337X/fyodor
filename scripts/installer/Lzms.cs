using System;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;

namespace FyodorSetup
{
    // Windows Compression API in buffer mode. Bound the one-shot allocation
    // independently of the compressed header. Larger custom packages stay ZIPs.
    public static class Lzms
    {
        public const int MaxBytes = 256 * 1024 * 1024;
        const int Algorithm = 5; // COMPRESS_ALGORITHM_LZMS

#if !FYODOR_INSTALLER
        [DllImport("cabinet.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool CreateCompressor(int algorithm, IntPtr allocator, out IntPtr handle);
        [DllImport("cabinet.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool SetCompressorInformation(IntPtr handle, int kind, ref uint value, IntPtr size);
        [DllImport("cabinet.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool Compress(IntPtr handle, byte[] source, IntPtr length,
            [Out] byte[] target, IntPtr capacity, out IntPtr written);
        [DllImport("cabinet.dll")]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool CloseCompressor(IntPtr handle);

        public static void Pack(string source, string destination)
        {
            if (new FileInfo(source).Length > MaxBytes) throw new InvalidDataException("Package too large.");
            byte[] input = File.ReadAllBytes(source);
            byte[] output = new byte[input.Length + 65536];
            IntPtr handle, written;
            if (!CreateCompressor(Algorithm, IntPtr.Zero, out handle)) throw new Win32Exception();
            try
            {
                uint blockSize = 32 * 1024 * 1024;
                if (!SetCompressorInformation(handle, 1, ref blockSize, (IntPtr)sizeof(uint)) ||
                    !Compress(handle, input, (IntPtr)input.Length, output, (IntPtr)output.Length, out written))
                    throw new Win32Exception();
                using (var file = new FileStream(destination, FileMode.CreateNew, FileAccess.Write))
                    file.Write(output, 0, written.ToInt32());
            }
            finally { CloseCompressor(handle); }
        }
#endif

        [DllImport("cabinet.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool CreateDecompressor(int algorithm, IntPtr allocator, out IntPtr handle);
        [DllImport("cabinet.dll", SetLastError = true)]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool Decompress(IntPtr handle, byte[] source, IntPtr length,
            [Out] byte[] target, IntPtr capacity, out IntPtr written);
        [DllImport("cabinet.dll")]
        [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
        static extern bool CloseDecompressor(IntPtr handle);

        public static MemoryStream Expand(Stream data, int length)
        {
            if (length <= 0 || length > MaxBytes || data.Length <= 0 || data.Length > MaxBytes)
                throw new InvalidDataException("Invalid compressed package size.");
            byte[] input = new BinaryReader(data).ReadBytes((int)data.Length);
            if (input.Length != data.Length) throw new InvalidDataException("Incomplete package.");
            byte[] output = new byte[length];
            IntPtr handle, written;
            if (!CreateDecompressor(Algorithm, IntPtr.Zero, out handle)) throw new Win32Exception();
            try
            {
                if (!Decompress(handle, input, (IntPtr)input.Length, output, (IntPtr)length, out written) ||
                    written.ToInt64() != length)
                    throw new InvalidDataException("The compressed package is damaged.");
                return new MemoryStream(output, false);
            }
            finally { CloseDecompressor(handle); }
        }
    }
}

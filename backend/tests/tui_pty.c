/* Drive a child through a private POSIX PTY. The JS tests send length-prefixed
 * (input bytes, expected output bytes) pairs, including malformed UTF-8. */
#define _XOPEN_SOURCE 600
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static long long milliseconds(void) {
    struct timespec now;
    if (clock_gettime(CLOCK_MONOTONIC, &now)) return 0;
    return (long long)now.tv_sec * 1000 + now.tv_nsec / 1000000;
}

static int exchange(int master, const unsigned char *keys, size_t count,
                    const unsigned char *needle, size_t length) {
    unsigned char data[65536 + 1024];
    size_t kept = 0, written = 0;
    long long limit = milliseconds() + (count > 4096 ? 18000 : 8000);
    while (milliseconds() < limit) {
        struct pollfd io = { master, POLLIN, 0 };
        if (written < count) io.events |= POLLOUT;
        int ready = poll(&io, 1, 100);
        if (ready < 0 && errno != EINTR) break;
        if (ready < 1) continue;
        /* Keep draining repaint output even during large writes. */
        if (io.revents & POLLIN) {
            ssize_t bytes = read(master, data + kept, 65536);
            if (bytes <= 0) {
                if (bytes < 0 && (errno == EAGAIN || errno == EINTR)) continue;
                break;
            }
            size_t total = kept + (size_t)bytes;
            if (written == count) {
                for (size_t i = 0; i + length <= total; ++i)
                    if (data[i] == needle[0] && !memcmp(data + i, needle, length)) return 1;
            }
            kept = total < length ? total : length - 1;
            memmove(data, data + total - kept, kept);
        }
        if (io.revents & POLLOUT) {
            size_t left = count - written;
            ssize_t bytes = write(master, keys + written, left < 256 ? left : 256);
            if (bytes < 0 && errno != EAGAIN && errno != EINTR) break;
            if (bytes > 0) written += (size_t)bytes;
        }
    }
    fprintf(stderr, "Missing PTY output '%.*s' after %zu/%zu input bytes\n",
            (int)length, (const char *)needle, written, count);
    return 0;
}

static int exercise(int master) {
    unsigned char header[4], keys[16384], needle[1024];
    for (;;) {
        if (fread(header, 1, 4, stdin) != 4) return 0;
        size_t n = (size_t)header[0] + 256u * header[1];
        size_t m = (size_t)header[2] + 256u * header[3];
        if (!n && !m) return 1;
        if (n > sizeof(keys) || !m || m > sizeof(needle) ||
            fread(keys, 1, n, stdin) != n || fread(needle, 1, m, stdin) != m ||
            !exchange(master, keys, n, needle, m)) return 0;
    }
}

static int restored(int slave, const struct termios *before) {
    struct termios after;
    return !tcgetattr(slave, &after) &&
        after.c_iflag == before->c_iflag && after.c_oflag == before->c_oflag &&
        after.c_cflag == before->c_cflag && after.c_lflag == before->c_lflag &&
        !memcmp(after.c_cc, before->c_cc, sizeof(after.c_cc)) &&
        cfgetispeed(&after) == cfgetispeed(before) && cfgetospeed(&after) == cfgetospeed(before);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    int master = posix_openpt(O_RDWR | O_NOCTTY);
    if (master < 0 || grantpt(master) || unlockpt(master)) {
        perror("Opening PTY");
        return 1;
    }
    char *path = ptsname(master);
    int slave = path ? open(path, O_RDWR | O_NOCTTY) : -1;
    struct termios original;
    struct winsize size = { 28, 100, 0, 0 };
    if (slave < 0 || tcgetattr(slave, &original) ||
        ioctl(slave, TIOCSWINSZ, &size) || fcntl(master, F_SETFL, O_NONBLOCK)) {
        perror("Configuring PTY");
        return 1;
    }
    pid_t pid = fork();
    if (pid < 0) return 1;
    if (pid == 0) {
        close(master);
        for (int fd = 0; fd < 3; fd++) if (dup2(slave, fd) < 0) _exit(126);
        close(slave);
        execv(argv[1], argv + 1);
        _exit(127);
    }
    int ok = exercise(master), status = 0;
    long long limit = milliseconds() + 5000;
    pid_t done = 0;
    while (ok && !done && milliseconds() < limit) {
        done = waitpid(pid, &status, WNOHANG);
        if (!done) poll(NULL, 0, 10);
    }
    if (done != pid) {
        kill(pid, SIGKILL);
        waitpid(pid, NULL, 0);
        ok = 0;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || !restored(slave, &original)) {
        fputs("TUI exited abnormally or failed to restore terminal settings\n", stderr);
        ok = 0;
    }
    close(slave);
    close(master);
    return ok ? 0 : 1;
}

#include "plat.h"
#include "thread-plat.h"

#include <stdarg.h>

#if !defined(_WIN32) && !defined(_WIN64)
#include <pthread.h>
#endif

#define LOG_LINE_BYTES 2048
#define LOG_QUEUE_BYTES (1 * M)

int log_level;

typedef void (*AimdoLogCallback)(int level, const char *message);

/* A queued line: this header, then the text with its terminator. */
typedef struct LogLine {
    int32_t level;
    uint32_t length;
} LogLine;

/* A thread that logs may hold an allocator's lock, the caller's or this
 * library's, and the callback may run anything, so the two never meet: a line
 * logged while a callback is registered is queued here and reaches the callback
 * only on a thread that calls deliver_log_lines().
 */
static AimdoLogCallback log_callback;
/* Nothing is called while this is held, so it is safe to take under any lock. */
static Mutex log_queue_lock;
static CondVar log_queue_filled;
static char log_buffers[2][LOG_QUEUE_BYTES];
static char *log_pending = log_buffers[0];
static size_t log_pending_bytes;
static uint64_t log_dropped;
static bool log_delivering;

static void log_write_stderr(const char *message) {
    fputs(message, stderr);
    fflush(stderr);
}

#if !defined(_WIN32) && !defined(_WIN64)
static void log_fork_prepare(void) { mutex_lock(log_queue_lock); }
static void log_fork_parent(void) { mutex_unlock(log_queue_lock); }

static void log_fork_child(void) {
    /* The thread that was delivering does not exist here. */
    log_delivering = false;
    mutex_unlock(log_queue_lock);
}
#endif

static bool log_queue_init(void) {
    Mutex lock;

    if (log_queue_lock) {
        return true;
    }
    lock = mutex_create();
    log_queue_filled = condvar_create();
    if (!lock || !log_queue_filled) {
        mutex_destroy(lock);
        condvar_destroy(log_queue_filled);
        log_queue_filled = NULL;
        return false;
    }
    log_queue_lock = lock;
#if !defined(_WIN32) && !defined(_WIN64)
    pthread_atfork(log_fork_prepare, log_fork_parent, log_fork_child);
#endif
    return true;
}

/* Lines queued for a callback that is unregistered go to stderr, as lines do
 * without one. A delivery already running keeps the callback it started with:
 * stop it before releasing that callback.
 */
SHARED_EXPORT
void set_log_callback(AimdoLogCallback callback) {
    if (!log_queue_init()) {
        return;
    }

    mutex_lock(log_queue_lock);
    log_callback = callback;
    if (!callback) {
        for (size_t offset = 0; offset < log_pending_bytes;) {
            LogLine line;

            memcpy(&line, log_pending + offset, sizeof(line));
            log_write_stderr(log_pending + offset + sizeof(line));
            offset += sizeof(line) + line.length;
        }
        log_pending_bytes = 0;
    }
    mutex_unlock(log_queue_lock);
}

/* False when no callback is registered and the caller writes the line itself. */
static bool log_queue_line(int level, const char *message) {
    LogLine line = { .level = level, .length = (uint32_t)strlen(message) + 1 };
    bool registered;

    if (!log_callback) {
        return false;
    }

    mutex_lock(log_queue_lock);
    registered = log_callback != NULL;
    if (registered) {
        /* A full queue drops the line: this thread must not wait for the reader. */
        if (sizeof(line) + line.length > LOG_QUEUE_BYTES - log_pending_bytes) {
            log_dropped++;
        } else {
            memcpy(log_pending + log_pending_bytes, &line, sizeof(line));
            memcpy(log_pending + log_pending_bytes + sizeof(line), message, line.length);
            log_pending_bytes += sizeof(line) + line.length;
            condvar_signal(log_queue_filled);
        }
    }
    mutex_unlock(log_queue_lock);
    return registered;
}

/* Hands the queued lines to the callback on the calling thread, in the order
 * they were logged, and returns how many. With nothing queued it waits up to
 * wait_ms for a line. One thread delivers at a time; another caller gets 0.
 */
SHARED_EXPORT
int deliver_log_lines(unsigned int wait_ms) {
    AimdoLogCallback callback;
    char *lines;
    size_t bytes;
    uint64_t dropped;
    int delivered = 0;

    if (!log_queue_lock) {
        return 0;
    }

    mutex_lock(log_queue_lock);
    if (wait_ms && log_callback && !log_delivering && !log_pending_bytes) {
        condvar_wait_ms(log_queue_filled, log_queue_lock, wait_ms);
    }
    callback = log_callback;
    if (!callback || log_delivering || !log_pending_bytes) {
        mutex_unlock(log_queue_lock);
        return 0;
    }
    lines = log_pending;
    bytes = log_pending_bytes;
    dropped = log_dropped;
    log_pending = lines == log_buffers[0] ? log_buffers[1] : log_buffers[0];
    log_pending_bytes = 0;
    log_dropped = 0;
    log_delivering = true;
    mutex_unlock(log_queue_lock);

    for (size_t offset = 0; offset < bytes; delivered++) {
        LogLine line;

        memcpy(&line, lines + offset, sizeof(line));
        callback(line.level, lines + offset + sizeof(line));
        offset += sizeof(line) + line.length;
    }
    if (dropped) {
        char message[LOG_LINE_BYTES];

        snprintf(message, sizeof(message), "aimdo: %s:%d:%s:%llu log lines were dropped, the queue was full\n",
                 __FILE__, __LINE__, get_level_str(WARNING), (ull)dropped);
        callback(WARNING, message);
    }

    mutex_lock(log_queue_lock);
    log_delivering = false;
    mutex_unlock(log_queue_lock);
    return delivered;
}

void aimdo_log(int level, const char *file, int line, const char *format, ...) {
    char message[LOG_LINE_BYTES];
    int prefix_length;
    size_t prefix;
    va_list args;

    prefix_length = snprintf(message, sizeof(message), "aimdo: %s:%d:%s:",
                             file, line, get_level_str(level));
    if (prefix_length < 0) {
        return;
    }
    prefix = MIN((size_t)prefix_length, sizeof(message) - 1);
    va_start(args, format);
    vsnprintf(message + prefix, sizeof(message) - prefix, format, args);
    va_end(args);

    if (!log_queue_line(level, message)) {
        log_write_stderr(message);
    }
}

static inline void set_log_level(int level) {
    log_level = level;
}

SHARED_EXPORT void set_log_level_none() { set_log_level(__NONE__); }
SHARED_EXPORT void set_log_level_critical() { set_log_level(CRITICAL); }
SHARED_EXPORT void set_log_level_error() { set_log_level(AIMDO_LOG_ERROR); }
SHARED_EXPORT void set_log_level_warning() { set_log_level(WARNING); }
SHARED_EXPORT void set_log_level_info() { set_log_level(INFO); }
SHARED_EXPORT void set_log_level_debug() { set_log_level(DEBUG); }
SHARED_EXPORT void set_log_level_verbose() { set_log_level(VERBOSE); }
SHARED_EXPORT void set_log_level_vverbose() { set_log_level(VVERBOSE); }

static const char *level_strs [] = {
    #define LEVEL_STR1(L) [L] = #L
    LEVEL_STR1(ALL),
    LEVEL_STR1(CRITICAL),
    [AIMDO_LOG_ERROR] = "ERROR",
    LEVEL_STR1(WARNING),
    LEVEL_STR1(INFO),
    LEVEL_STR1(DEBUG),
    LEVEL_STR1(VERBOSE),
    LEVEL_STR1(VVERBOSE),
};

const char *get_level_str(int level) {
    if (level < 0 || level > VVERBOSE) {
        return "UNKNOWN";
    }
    return level_strs[level];
}

uint64_t log_shot_counter;

void log_reset_shots() {
    log_shot_counter++;
}

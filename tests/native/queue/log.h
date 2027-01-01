#pragma once
// Evaluate the log arguments as with debug logging enabled. In particular,
// reads of the number of listeners must also be protected by the mutex.
template <typename... T> static void log_event(const T &...) {}
#define LOG_INF(...) log_event(__VA_ARGS__)
#define LOG_WRN(...) log_event(__VA_ARGS__)
#define LOG_ERR(...) log_event(__VA_ARGS__)
#define LOG_DBG(...) log_event(__VA_ARGS__)
#define SRV_WRN(...) log_event(__VA_ARGS__)
#define SRV_DBG(...) log_event(__VA_ARGS__)

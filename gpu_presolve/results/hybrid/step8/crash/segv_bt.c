// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A preloaded handler that writes the backtrace of the faulting thread to the error output and
// to $SEGV_BT_PREFIX.<pid>, and then lets the signal end the process as before.
#define _GNU_SOURCE
#include <execinfo.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

static char prefix[400];

static void handler(int sig, siginfo_t* info, void* context)
{
  (void)context;
  void* frames[64];
  char name[32] = "";
  char head[300];
  char path[480];
  prctl(PR_GET_NAME, name, 0, 0, 0);
  int n = snprintf(head, sizeof head, "SEGV_BT signal %d addr %p tid %ld thread %s pid %d\n", sig,
                   info->si_addr, (long)syscall(SYS_gettid), name, (int)getpid());
  int count = backtrace(frames, 64);
  if (write(2, head, n) < 0) {}
  backtrace_symbols_fd(frames, count, 2);
  if (prefix[0] != 0) {
    snprintf(path, sizeof path, "%s.%d", prefix, (int)getpid());
    int fd = open(path, O_CREAT | O_WRONLY | O_APPEND, 0644);
    if (fd >= 0) {
      if (write(fd, head, n) < 0) {}
      backtrace_symbols_fd(frames, count, fd);
      int maps = open("/proc/self/maps", O_RDONLY);
      if (maps >= 0) {
        char buffer[4096];
        ssize_t got;
        if (write(fd, "MAPS\n", 5) < 0) {}
        while ((got = read(maps, buffer, sizeof buffer)) > 0) {
          if (write(fd, buffer, (size_t)got) < 0) { break; }
        }
        close(maps);
      }
      close(fd);
    }
  }
}

__attribute__((constructor)) static void install(void)
{
  const char* p = getenv("SEGV_BT_PREFIX");
  if (p != NULL) { snprintf(prefix, sizeof prefix, "%s", p); }
  void* warm[2];
  backtrace(warm, 2);
  struct sigaction action;
  memset(&action, 0, sizeof action);
  action.sa_sigaction = handler;
  action.sa_flags     = SA_SIGINFO | SA_RESETHAND;
  sigaction(SIGSEGV, &action, NULL);
  sigaction(SIGBUS, &action, NULL);
  sigaction(SIGABRT, &action, NULL);
  sigaction(SIGFPE, &action, NULL);
}

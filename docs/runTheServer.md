---
title: "Start and configure the G2S server"
description: "Start G2S, set the listening port, choose when to shut down an idle server and control how long to keep simulation data."
author:
  - Mathieu Gravey
date: 2023-03-13
toc-depth: 2
seo:
  type: TechArticle
---

# Run the server
For a source build, run `./build/c++-build/g2s_server -kod` from the repository root. For an Intel build, use `./build/intel-build/g2s_server -kod`. Keep that terminal open while using the client.

If you installed the [Homebrew formula](installation/server.html), use `g2s server -kod` in the foreground. Run `g2s --help` for help. Older launchers pass `g2s server --help` through to the server and can start it. To run it as a service instead, use `brew services start open-geocomputing/brew/g2s` and `brew services stop open-geocomputing/brew/g2s`. The Homebrew launcher also provides `g2s enable` and `g2s disable`.

Server instances on the same host share `/tmp/G2S`, even on different ports. Starting a server without `-kod` clears previous data and logs. With `-kod`, the server still removes files older than `-age` (one day by default). Save results you need elsewhere. Runtime directories use group-writable permissions (`0770`), so shared deployments should use a service user and trusted group.

### Parameterization

| Flag | Description |
| --- | --- |
| `-d` | Run as daemon |
| `-To n` | Set the ZeroMQ socket timeout in seconds. The server continues running when idle. |
| `-p` | Select a specific port for the server (default: 8128) |
| `-kod` | Keep previous files up to the age limit at startup |
| `-age` | Set the time in second after files need to be removed (default: 86400 s = 1d) |

#### Advanced parameters

| Flag | Description |
| --- | --- |
| `-mT` | Single job at a time (excludes the use of -after, only use if you're sure to be the only one accessing the server) |
| `-fM` | Run as a function, without fork |
| `-maxCJ n` | Limit the maximum number of jobs running in parallel. |

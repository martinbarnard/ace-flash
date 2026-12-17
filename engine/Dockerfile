# GCC 13 on Ubuntu 22.04, so the result runs on this host's glibc. CUDA is mounted from the host, not installed.
FROM ubuntu:22.04
RUN apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq software-properties-common \
 && add-apt-repository -y ppa:ubuntu-toolchain-r/test && apt-get update -qq \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq gcc-13 g++-13 cmake ninja-build git && rm -rf /var/lib/apt/lists/*
ENV CC=gcc-13 CXX=g++-13 CUDAHOSTCXX=g++-13 PATH=/usr/local/cuda-12.8/bin:/usr/sbin:/usr/bin:/sbin:/bin

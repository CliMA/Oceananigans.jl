#!/usr/bin/env bash
set +e
echo A672BEGIN
date -u
echo "A672_ID=$(id)"
echo "A672_HOST=$(hostname)"
echo "A672_NPROC=$(nproc)"
echo "A672_UNAME=$(uname -a)"
echo "A672_CGROUP1=$(head -1 /proc/1/cgroup 2>/dev/null)"
if [ -f /.dockerenv ]; then echo A672_DOCKERENV_PRESENT; else echo A672_DOCKERENV_ABSENT; fi
tr '\0' ' ' < /proc/1/cmdline 2>/dev/null; echo
echo "A672_GPUCOUNT_SMI=$(nvidia-smi -L 2>/dev/null | wc -l)"
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader
echo A672_DEV
ls -l /dev/nvidia* 2>/dev/null
echo "A672_DEVCOUNT=$(ls /dev/nvidia[0-9]* 2>/dev/null | wc -l)"
echo A672_ENV
env | grep -E '^(CUDA|NVIDIA)_' | sed 's/=.*/=<set>/'
echo A672_PROCGPU
ls /proc/driver/nvidia/gpus/ 2>/dev/null
cat /proc/driver/nvidia/gpus/*/information 2>/dev/null | head -60
echo "A672_PROCGPUCOUNT=$(ls -d /proc/driver/nvidia/gpus/*/ 2>/dev/null | wc -l)"
echo A672_PCI
nvidia-smi --query-gpu=index,pci.bus_id,pci.device_id,pci.sub_device_id --format=csv,noheader
nvidia-smi pci.device_id 2>&1 | head -3
echo A672_SYSFS10DE
for f in /sys/bus/pci/devices/*/vendor; do v=$(cat "$f" 2>/dev/null); if [ "$v" = "0x10de" ]; then echo "A672_NVIDIA_PCI $f"; fi; done
echo A672_SMI_Q
nvidia-smi -q -d PRODUCT 2>/dev/null | head -60
echo A672_WIDEN_CVD
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 nvidia-smi -L 2>&1 | head -12
echo A672_WIDEN_NVD
NVIDIA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 nvidia-smi -L 2>&1 | head -12
echo A672_DOCKER
command -v docker && docker version --format '{{.Server.Version}}' 2>&1 | head -2
if [ -S /var/run/docker.sock ]; then
  echo A672_DOCKER_SOCKET_PRESENT
  docker info --format '{{json .Runtimes}}' 2>&1 | head -2
  docker images --format '{{.Repository}}:{{.Tag}}' 2>&1 | head -10
  DOUT=$(timeout 180 docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi -L 2>&1); DRC=$?
  echo "$DOUT" | head -12
  echo "A672_DOCKER_GPUSALL_RC=$DRC"
else
  echo A672_DOCKER_SOCKET_ABSENT
fi
echo A672_S1_END
echo A672_SLEEP_250
sleep 250
echo A672_S2
date -u
nvidia-smi -L
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu --format=csv,noheader
ls -l /dev/nvidia* 2>/dev/null
echo A672END

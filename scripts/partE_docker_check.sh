#!/usr/bin/env bash
# Builds the image, runs the container, calls /health, and writes the evidence to logs/docker_evidence.txt.
# Run from the repository root: bash scripts/partE_docker_check.sh
set -u
mkdir -p logs
{
  echo '$ docker build -t order-intel-api .'
  docker build -t order-intel-api . 2>&1 | tail -n 15
  echo "build exit status: ${PIPESTATUS[0]}"
  echo '$ docker run -d --rm -p 8000:8000 --name order-intel order-intel-api'
  docker run -d --rm -p 8000:8000 --name order-intel order-intel-api
  sleep 25
  echo '$ curl -s http://localhost:8000/health'
  curl -s http://localhost:8000/health; echo
  echo '$ docker image ls order-intel-api'
  docker image ls order-intel-api
  echo '$ docker logs order-intel | tail -n 5'
  docker logs order-intel 2>&1 | tail -n 5
  docker stop order-intel >/dev/null
} > logs/docker_evidence.txt 2>&1
cat logs/docker_evidence.txt

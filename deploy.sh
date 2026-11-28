#!/bin/bash
# Build the Docker image and push it to Docker Hub.
# Log in first with: docker login
# Override any value with environment variables, e.g.:
#   DOCKER_USERNAME=me TAG=v1.1.0 ./deploy.sh
set -euo pipefail

DOCKER_USERNAME="${DOCKER_USERNAME:-vikrant48}"
IMAGE_NAME="${IMAGE_NAME:-pdf-rag-service-backend}"
TAG="${TAG:-v1.0.0}"
FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
RED='\033[0;31m'
NC='\033[0m'

trap 'echo -e "${RED}Deployment failed.${NC}"' ERR

echo -e "${GREEN}Building Docker image (linux/amd64): ${FULL_IMAGE_NAME}...${NC}"
docker build --platform linux/amd64 -t "${FULL_IMAGE_NAME}" .

echo -e "${GREEN}Pushing to Docker Hub...${NC}"
docker push "${FULL_IMAGE_NAME}"

echo -e "${GREEN}Deployment complete!${NC}"
echo -e "${CYAN}Your image is available at: ${FULL_IMAGE_NAME}${NC}"

# Cleanup dangling images (prevents <none>:<none> buildup)
docker image prune -f

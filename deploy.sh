#!/bin/bash
# Docker deployment script for PDF RAG service

DOCKER_USERNAME="vikrant48"
IMAGE_NAME="pdf-rag-service-backend"
TAG="v1.0.0"
FULL_IMAGE_NAME="${DOCKER_USERNAME}/${IMAGE_NAME}:${TAG}"

GREEN='\033[0;32m'
CYAN='\033[0;36m'
RED='\033[0;31m'
NC='\033[0m'

Write-Host "Building Docker image (linux/amd64): $FULL_IMAGE_NAME..." -ForegroundColor Green
docker build --platform linux/amd64 -t $FULL_IMAGE_NAME .

if [ $? -ne 0 ]; then
    echo -e "${RED}Docker build failed!${NC}"
    exit 1
fi

echo -e "${GREEN}Pushing to Docker Hub...${NC}"
docker push "${FULL_IMAGE_NAME}"

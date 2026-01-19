#!/bin/bash
# Auto-format code script
# Automatically formats Python code using isort and black

set -e  # Exit on first error

echo "================================"
echo "Auto-formatting Python Code"
echo "================================"
echo ""

# Color codes for output
GREEN='\033[0;32m'
NC='\033[0m' # No Color

# 1. Sort imports with isort
echo "1. Sorting imports with isort..."
uv run isort backend/
echo -e "${GREEN}✓ Imports sorted${NC}"
echo ""

# 2. Format code with black
echo "2. Formatting code with black..."
uv run black backend/
echo -e "${GREEN}✓ Code formatted${NC}"
echo ""

echo "================================"
echo -e "${GREEN}Formatting complete! ✓${NC}"
echo "You can now run './check.sh' to verify code quality."

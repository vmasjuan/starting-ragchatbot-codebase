#!/bin/bash
# Code quality check script
# Runs all code quality tools: black, isort, flake8, and mypy

set -e  # Exit on first error

echo "================================"
echo "Running Code Quality Checks"
echo "================================"
echo ""

# Color codes for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Track overall success
ALL_PASSED=true

# 1. Check code formatting with black (dry-run)
echo "1. Checking code formatting with black..."
if uv run black --check backend/; then
    echo -e "${GREEN}✓ Black formatting check passed${NC}"
else
    echo -e "${RED}✗ Black formatting issues found. Run './format.sh' to fix.${NC}"
    ALL_PASSED=false
fi
echo ""

# 2. Check import sorting with isort (dry-run)
echo "2. Checking import sorting with isort..."
if uv run isort --check-only backend/; then
    echo -e "${GREEN}✓ Import sorting check passed${NC}"
else
    echo -e "${RED}✗ Import sorting issues found. Run './format.sh' to fix.${NC}"
    ALL_PASSED=false
fi
echo ""

# 3. Lint with flake8
echo "3. Running linter (flake8)..."
if uv run flake8 backend/; then
    echo -e "${GREEN}✓ Flake8 linting passed${NC}"
else
    echo -e "${RED}✗ Flake8 linting found issues${NC}"
    ALL_PASSED=false
fi
echo ""

# 4. Type checking with mypy
echo "4. Running type checker (mypy)..."
if uv run mypy backend/; then
    echo -e "${GREEN}✓ Type checking passed${NC}"
else
    echo -e "${YELLOW}⚠ Type checking found issues (non-blocking)${NC}"
    # Don't fail on mypy errors as they're warnings
fi
echo ""

# 5. Run tests
echo "5. Running tests..."
if uv run pytest backend/tests/ -v; then
    echo -e "${GREEN}✓ All tests passed${NC}"
else
    echo -e "${RED}✗ Some tests failed${NC}"
    ALL_PASSED=false
fi
echo ""

# Final summary
echo "================================"
if [ "$ALL_PASSED" = true ]; then
    echo -e "${GREEN}All checks passed! ✓${NC}"
    exit 0
else
    echo -e "${RED}Some checks failed. Please review the output above.${NC}"
    exit 1
fi

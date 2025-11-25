#!/bin/bash

# Script to generate traffic for testing Grafana dashboard

echo "Generating traffic to populate Grafana metrics..."

# Make requests with existing users (from your model)
echo "Testing with regular users..."
for i in {1..50}; do
    curl -s http://localhost:8080/recommend/$i > /dev/null
    echo -n "."
done
echo ""

# Make requests with cold start users (users not in model)
echo "Testing with cold start users..."
for i in {999990..999999}; do
    curl -s http://localhost:8080/recommend/$i > /dev/null
    echo -n "."
done
echo ""

# Make some invalid requests to generate errors
echo "Generating some errors..."
curl -s http://localhost:8080/recommend/invalid > /dev/null
curl -s http://localhost:8080/recommend/-1 > /dev/null
curl -s http://localhost:8080/recommend/0 > /dev/null
echo ""

# Check metrics endpoint
echo "Checking metrics..."
echo "Cold start users:"
curl -s http://localhost:8080/metrics | grep cold_start_users_total

echo "Recommendation diversity:"
curl -s http://localhost:8080/metrics | grep recommendation_diversity

echo "Errors:"
curl -s http://localhost:8080/metrics | grep recommendation_errors_total

echo "Refresh your dashboard at http://fall2025-comp585-7.cs.mcgill.ca:3000"


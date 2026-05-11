# Module 2: Fleet Selector (Genetic Algorithm)

## Overview
Once the city layout is validated, the simulation must decide how many drones to purchase. The Fleet Selector is responsible for balancing a strict financial budget against the operational need for delivery drones. It utilizes a **Genetic Algorithm (GA)** to evolve the best possible fleet composition.

## The Problem Space
The algorithm is optimizing for two variables:
1. `n_light`: Number of Light Drones (Cost: $1,200, Payload: 2kg).
2. `n_heavy`: Number of Heavy Drones (Cost: $3,000, Payload: 5kg).

## How the Genetic Algorithm Works

### Step 1: Initialization
The GA generates a randomized starting population of 20 different "chromosomes." A chromosome in this context is simply a pair of numbers, e.g., `(4, 2)` representing 4 Light drones and 2 Heavy drones. The initialization script ensures these random guesses consume between 40% and 100% of the available budget.

### Step 2: Fitness Function (Evaluation)
Every chromosome in the population is scored by the `fitness()` function. The fitness score is calculated using three metrics:
1. **Coverage (Positive weight):** How much total city demand can this fleet handle?
2. **Throughput (Positive weight):** How many parallel deliveries can happen at once?
3. **Cost efficiency (Negative weight):** Overspending is penalized. Any chromosome that exceeds the budget immediately receives a massive penalty (-999.0 score).

### Step 3: Selection (Tournament)
The algorithm uses **Tournament Selection**. It randomly selects 3 chromosomes from the population, pits them against each other, and takes the one with the highest fitness score to be a "parent" for the next generation.

### Step 4: Crossover and Mutation
* **Crossover:** Two parent chromosomes are merged to create a child. For example, Parent A `(5, 1)` and Parent B `(2, 3)` might produce a child with `(5, 3)`.
* **Mutation:** A tiny random change is introduced (e.g., adding or removing a single drone) to ensure the algorithm explores new possibilities and doesn't get stuck in a local minimum.

### Step 5: Iteration and Convergence
This process repeats for 80 generations. Because the search space for this specific problem is very small (due to the constraints of a $12,000 budget), the GA typically finds the mathematically perfect optimal solution within the very first generation (Generation 0), causing the historical fitness chart to appear as a flat horizontal line.

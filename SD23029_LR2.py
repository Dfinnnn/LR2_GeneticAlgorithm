#library
import numpy as np
import random

#Define Parameter
POP_SIZE = 300
CHROM_LENGTH = 80
GENERATIONS = 50
MUTATION_RATE = 0.01
TOURNAMENT_K = 3

#Fitness Function 
def fitness(x: np.ndarray) -> float:
    """
    Fitness reaches maximum value (80)
    when chromosome contains exactly 50 ones.
    Otherwise, it decreases linearly by the deviation.
    """
    ones = int(np.sum(x))
    return 80.0 - abs(50 - ones)

#Initial Population
def init_population() -> np.ndarray:
    return np.random.randint(0, 2, size=(POP_SIZE, CHROM_LENGTH), dtype=np.int8)

#Tournament Selection
def tournament_selection(pop: np.ndarray, fit: np.ndarray) -> np.ndarray:
    idxs = random.sample(range(POP_SIZE), TOURNAMENT_K)
    best_idx = max(idxs, key=lambda i: fit[i])
    return pop[best_idx].copy()

#One point Crossover 
def one_point_crossover(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    point = random.randint(1, CHROM_LENGTH - 1)
    c1 = np.concatenate([a[:point], b[point:]])
    c2 = np.concatenate([b[:point], a[point:]])
    return c1, c2

#Mutation
def bit_mutation(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    for i in range(CHROM_LENGTH):
        if random.random() < MUTATION_RATE:
            y[i] = 1 - y[i]  # flip bit
    return y

#Genetic Algorithm 
def genetic_algorithm():
    pop = init_population()

    for gen in range(GENERATIONS):
        fit = np.array([fitness(ind) for ind in pop])

        new_pop = []

        while len(new_pop) < POP_SIZE:
            p1 = tournament_selection(pop, fit)
            p2 = tournament_selection(pop, fit)

            c1, c2 = one_point_crossover(p1, p2)

            c1 = bit_mutation(c1)
            c2 = bit_mutation(c2)

            new_pop.append(c1)
            if len(new_pop) < POP_SIZE:
                new_pop.append(c2)

        pop = np.array(new_pop)

        # Progress report
        best_idx = np.argmax(fit)
        best_fit = fit[best_idx]
        ones = int(np.sum(pop[best_idx]))
        print(f"Generation {gen+1}: Best fitness = {best_fit}, Ones = {ones}")

    return pop[best_idx]

if __name__ == "__main__":
    best = genetic_algorithm()
    print("\n===== FINAL RESULT =====")
    print("Best Chromosome:", ''.join(str(int(b)) for b in best))
    print("Number of ones:", int(np.sum(best)))
    print("Final Fitness:", fitness(best))
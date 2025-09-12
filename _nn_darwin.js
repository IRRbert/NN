// A neuron in the evolving network.
class EvolvingNeuron {
    constructor(id, layer, bias = (Math.random() * 2 - 1)) {
        this.id = id;
        this.layer = layer; // 0=input, 1..N-1=hidden, N=output
        this.bias = bias;
        this.output = 0; // To store activation during feedforward
    }
}

// Represents a single network with an evolving topology for a SINGLE output.
class EvolvingNetwork {
    constructor(inputSize, potentialHiddenLayers, fillType = 'random', initialConnectionDensity = 0.1, neighborDistance = 1) {
        this.neurons = new Map(); // Map<neuronId, EvolvingNeuron>
        this.connections = new Map(); // Map<'fromId-toId', Connection>
        
        this.inputSize = inputSize;
        this.outputSize = 1; // This network is only responsible for one output
        this.potentialHiddenLayers = potentialHiddenLayers;
        this.initialConnectionDensity = initialConnectionDensity;
        this.maxNeuronsPerHiddenLayer = this.inputSize;
        this.neighborDistance = neighborDistance;

        const fillValue = (fillType === 'random') ? () => Math.random() * 2 - 1 : () => 0;

        // Create the single output neuron
        const outputLayerIndex = 1 + this.potentialHiddenLayers;
        const outputNeuronId = outputLayerIndex * 1000 + 0;
        this.neurons.set(outputNeuronId, new EvolvingNeuron(outputNeuronId, outputLayerIndex, fillValue()));

        // Create initial connections from inputs to the output
        const allInputIds = Array.from({ length: this.inputSize }, (_, i) => -(i + 1));
        const numberOfConnections = Math.round(this.inputSize * this.initialConnectionDensity);

        // Shuffle input IDs for random selection
        for (let i = allInputIds.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [allInputIds[i], allInputIds[j]] = [allInputIds[j], allInputIds[i]];
        }

        // Connect a random subset of inputs directly to the output neuron
        for (let i = 0; i < Math.min(numberOfConnections, allInputIds.length); i++) {
            const fromId = allInputIds[i];
            this.addConnection(fromId, outputNeuronId, fillValue());
        }
    }
    
    addConnection(fromId, toId, weight) {
        const fromLayer = this.getNeuronLayer(fromId);
        const toLayer = this.getNeuronLayer(toId);
        if (fromLayer >= toLayer) return;

        const key = `${fromId}-${toId}`;
        if (!this.connections.has(key)) {
            this.connections.set(key, { from: fromId, to: toId, weight: weight });
        }
    }

    getNeuronLayer(neuronId) {
        if (neuronId < 0) return 0; // Input layer
        return Math.floor(neuronId / 1000);
    }
    
    getPixelNeighbors(pixelIndex, inputCols, inputRows = inputCols, neighborDistance = 1) {
        const indices = [];
        const x = pixelIndex % inputCols;
        const y = Math.floor(pixelIndex / inputCols);
    
        for (let j = -neighborDistance; j <= neighborDistance; j++) {
            for (let i = -neighborDistance; i <= neighborDistance; i++) {
                const neighborX = x + i;
                const neighborY = y + j;
    
                if (neighborX >= 0 && neighborX < inputCols && neighborY >= 0 && neighborY < inputRows) {
                    indices.push(neighborY * inputCols + neighborX);
                }
            }
        }
        return indices;
    }

    feedforward(givenInputs) {
        const neuronOutputs = new Map();
        for (let i = 0; i < givenInputs.length; i++) {
            neuronOutputs.set(-(i + 1), givenInputs[i]);
        }
        
        const maxLayer = 1 + this.potentialHiddenLayers;
        for (let layer = 1; layer <= maxLayer; layer++) {
            for (const neuron of this.neurons.values()) {
                if (neuron.layer === layer) {
                    let sum = neuron.bias;
                    for (const conn of this.connections.values()) {
                        if (conn.to === neuron.id) {
                            const fromOutput = neuronOutputs.get(conn.from) || 0;
                            sum += fromOutput * conn.weight;
                        }
                    }
                    const output = 1 / (1 + Math.exp(-sum));
                    neuron.output = output;
                    neuronOutputs.set(neuron.id, output);
                }
            }
        }
        
        const outputLayerIndex = 1 + this.potentialHiddenLayers;
        const outputNeuronId = outputLayerIndex * 1000 + 0;
        return neuronOutputs.get(outputNeuronId) || 0;
    }

    clone() {
        const newNet = new EvolvingNetwork(this.inputSize, this.potentialHiddenLayers, 'zero', 0, this.neighborDistance);
        newNet.neurons.clear();
        newNet.connections.clear();

        for(const [id, neuron] of this.neurons.entries()) {
            const newNeuron = new EvolvingNeuron(neuron.id, neuron.layer, neuron.bias);
            newNeuron.output = neuron.output;
            newNet.neurons.set(id, newNeuron);
        }
        for(const [key, conn] of this.connections.entries()) {
            newNet.connections.set(key, {...conn});
        }
        return newNet;
    }

    mutate(mutationRate) {
        const p = mutationRate;

        // Structural Mutations
        for (let l = 1; l <= this.potentialHiddenLayers; l++) {
            for (let s = 0; s < this.maxNeuronsPerHiddenLayer; s++) {
                const id = l * 1000 + s;
                const neuronExists = this.neurons.has(id);

                if (neuronExists) {
                    if (Math.random() < p) {
                        this.neurons.delete(id);
                        const keysToDelete = [];
                        for (const [key, conn] of this.connections.entries()) {
                            if (conn.from === id || conn.to === id) keysToDelete.push(key);
                        }
                        for (const key of keysToDelete) this.connections.delete(key);
                    }
                } else {
                    if (Math.random() < p) {
                        this.neurons.set(id, new EvolvingNeuron(id, l));
                        const prevLayerIndex = l - 1;
                        if (l === 1) { // Special connection logic for the first hidden layer
                            const inputDim = Math.sqrt(this.inputSize);
                            if (Number.isInteger(inputDim)) {
                                const neighborIndices = this.getPixelNeighbors(s, inputDim, inputDim, this.neighborDistance);
                                for (const neighborIndex of neighborIndices) {
                                    this.addConnection(-(neighborIndex + 1), id, Math.random() * 2 - 1);
                                }
                            }
                        } else { // From another hidden layer
                            for (const prev of this.neurons.values()) {
                                if (prev.layer === prevLayerIndex && Math.random() < p) this.addConnection(prev.id, id, Math.random() * 2 - 1);
                            }
                        }

                        const outputLayerIndex = 1 + this.potentialHiddenLayers;
                        for (const out of this.neurons.values()) { // Connect to output
                            if (out.layer === outputLayerIndex && Math.random() < p) this.addConnection(id, out.id, Math.random() * 2 - 1);
                        }
                    }
                }
            }
        }

        // Structural Mutation: Add new connections randomly
        const addAttempts = Math.max(1, Math.floor(this.neurons.size / 10));
        const allNeuronIds = Array.from(this.neurons.keys());
        const inputIds = Array.from({length: this.inputSize}, (_, i) => -(i+1));
        const allPossibleFromIds = [...inputIds, ...allNeuronIds.filter(id => this.getNeuronLayer(id) < this.potentialHiddenLayers + 1)];

        if (allNeuronIds.length > 0 && allPossibleFromIds.length > 0) {
            for (let i = 0; i < addAttempts; i++) {
                if (Math.random() < p) {
                    const fromId = allPossibleFromIds[Math.floor(Math.random() * allPossibleFromIds.length)];
                    const toId = allNeuronIds[Math.floor(Math.random() * allNeuronIds.length)];

                    if (this.getNeuronLayer(fromId) >= this.getNeuronLayer(toId)) continue;
                    
                    this.addConnection(fromId, toId, (Math.random() * 2 - 1) * 0.5);
                }
            }
        }
        
        // Parameter Mutations & Connection Removal
        const connectionsToDelete = [];
        for (const [key, conn] of this.connections.entries()) {
            if (Math.random() < p) conn.weight += (Math.random() * 2 - 1) * p * 0.5;
            if (Math.random() < p / 4) connectionsToDelete.push(key);
        }
        for(const key of connectionsToDelete) this.connections.delete(key);
        
        for (const neuron of this.neurons.values()) {
            if (Math.random() < p) neuron.bias += (Math.random() * 2 - 1) * p * 0.5;
        }

        // Prune disconnected neurons
        let pruned;
        do {
            pruned = false;
            const toDelete = new Set();
            const connectedFrom = new Set(Array.from(this.connections.values()).map(c => c.from));
            const connectedTo = new Set(Array.from(this.connections.values()).map(c => c.to));
            for (const n of this.neurons.values()) {
                if (n.layer > 0 && n.layer <= this.potentialHiddenLayers) {
                    if (!connectedTo.has(n.id) || !connectedFrom.has(n.id)) toDelete.add(n.id);
                }
            }
            if (toDelete.size > 0) {
                pruned = true;
                for (const id of toDelete) this.neurons.delete(id);
                const connsToDelete = [];
                for (const [k, c] of this.connections.entries()) {
                    if (toDelete.has(c.from) || toDelete.has(c.to)) connsToDelete.push(k);
                }
                for (const k of connsToDelete) this.connections.delete(k);
            }
        } while (pruned);
    }

    prune() {
        // Remove zero-weight connections
        const epsilon = 1e-9; // Use a small epsilon for float comparison
        const connectionsToDelete = [];
        for (const [key, conn] of this.connections.entries()) {
            if (Math.abs(conn.weight) < epsilon) {
                connectionsToDelete.push(key);
            }
        }
        for (const key of connectionsToDelete) {
            this.connections.delete(key);
        }

        // Prune disconnected neurons (iteratively)
        let pruned;
        do {
            pruned = false;
            const toDelete = new Set();
            const connectedFrom = new Set(Array.from(this.connections.values()).map(c => c.from));
            const connectedTo = new Set(Array.from(this.connections.values()).map(c => c.to));
            for (const n of this.neurons.values()) {
                // Only prune hidden neurons
                if (n.layer > 0 && n.layer <= this.potentialHiddenLayers) {
                    if (!connectedTo.has(n.id) || !connectedFrom.has(n.id)) {
                        toDelete.add(n.id);
                    }
                }
            }
            if (toDelete.size > 0) {
                pruned = true;
                for (const id of toDelete) this.neurons.delete(id);
                const connsToDelete = [];
                for (const [k, c] of this.connections.entries()) {
                    if (toDelete.has(c.from) || toDelete.has(c.to)) connsToDelete.push(k);
                }
                for (const k of connsToDelete) this.connections.delete(k);
            }
        } while (pruned);
    }
}


export class NN_darwin {
    constructor(architecture, { eliteSize, hiddenLayerCount, fillType, initialConnectionDensity, useDevelopmentAid, minMutationRate, maxMutationRate, trainingMode, neighborDistance }) {
        this.inputSize = architecture[0];
        this.outputSize = architecture[architecture.length - 1];
        this.hiddenLayerCount = hiddenLayerCount;
        this.initialConnectionDensity = initialConnectionDensity;
        this.useDevelopmentAid = useDevelopmentAid || false;
        this.minMutationRate = minMutationRate !== undefined ? minMutationRate : 0.1;
        this.maxMutationRate = maxMutationRate !== undefined ? maxMutationRate : 0.2;
        this.eliteSize = eliteSize;
        this.populationSize = this.eliteSize * 10;
        this.trainingMode = trainingMode || 'individual';
        this.hasStructuralChange = true;
        this.neighborDistance = neighborDistance || 1;
        
        if (this.trainingMode === 'individual') {
            // Create a separate population for each output network.
            this.populations = [];
            for (let j = 0; j < this.outputSize; j++) {
                const population = [];
                for (let i = 0; i < this.populationSize; i++) {
                    population.push({
                        network: new EvolvingNetwork(this.inputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance),
                        fitness: 0
                    });
                }
                this.populations.push(population);
            }
            // `bestNetworks` stores the single best network from each population.
            this.bestNetworks = this.populations.map(pop => pop[0].network.clone());
        } else { // 'overall' training mode
            this.population = [];
            for (let i = 0; i < this.populationSize; i++) {
                const networks = [];
                for (let j = 0; j < this.outputSize; j++) {
                    networks.push(new EvolvingNetwork(this.inputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance));
                }
                this.population.push({ networks, fitness: 0 });
            }
             this.bestNetworks = this.population[0].networks.map(n => n.clone());
        }
        
        // `bestNetwork` is the container for the best set of networks for the UI
        this.bestNetwork = {
            networks: this.bestNetworks,
            fitness: 0
        };
    }

    addOutputPopulation(fillType = 'random') {
        this.outputSize++;
        
        if (this.trainingMode === 'individual') {
            const newPopulation = [];
            for (let i = 0; i < this.populationSize; i++) {
                newPopulation.push({
                    network: new EvolvingNetwork(this.inputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance),
                    fitness: 0
                });
            }
            this.populations.push(newPopulation);
            // Use the first new network as the initial "best" for this new output
            this.bestNetworks.push(newPopulation[0].network.clone());
        } else { // 'overall' training mode
            // In 'overall' mode, each individual in the single population gets a new network
            for (const individual of this.population) {
                individual.networks.push(new EvolvingNetwork(this.inputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance));
            }
            
            // Also update the `bestNetworks` array, which holds a clone of the best set of networks.
            // Add a new blank network to it.
            this.bestNetworks.push(new EvolvingNetwork(this.inputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance).clone());
        }

        // Make sure the main bestNetwork object is consistent
        this.bestNetwork.networks = this.bestNetworks;
    }

    feedforwardIndividual(networks, inputs) {
        return networks.map(network => network.feedforward(inputs));
    }

    // Calculates fitness for a single network on its specific binary task. ('individual' mode)
    calculateFitnessForOne(individual, inputs, targets, targetIndex) {
        let correct = 0;
        for (let i = 0; i < inputs.length; i++) {
            const output = individual.network.feedforward(inputs[i]);
            const isTarget = targets[i][targetIndex] === 1;
            const prediction = output > 0.5;
            if (prediction === isTarget) {
                correct++;
            }
        }
        individual.fitness = (correct / inputs.length) * 100;
    }

    // Calculates overall fitness for a combined set of networks. ('overall' mode)
    calculateOverallFitness(individual, inputs, targets) {
        let correctPredictions = 0;
        for (let i = 0; i < inputs.length; i++) {
            const outputs = this.feedforwardIndividual(individual.networks, inputs[i]);
            const predictedIndex = outputs.indexOf(Math.max(...outputs));
            const targetIndex = targets[i].indexOf(1);
            if (predictedIndex === targetIndex) {
                correctPredictions++;
            }
        }
        individual.fitness = (correctPredictions / inputs.length) * 100;
    }


    evolve(inputs, targets, pruneZeroWeights = false) {
        this.hasStructuralChange = false;

        if (this.trainingMode === 'individual') {
            this.evolveIndividually(inputs, targets, pruneZeroWeights);
        } else {
            this.evolveOverall(inputs, targets, pruneZeroWeights);
        }

        // After evolving, calculate overall system accuracy for the UI
        let overallCorrect = 0;
        for (let i = 0; i < inputs.length; i++) {
            const outputs = this.feedforward(inputs[i]); // uses bestNetworks
            const predictedIndex = outputs.indexOf(Math.max(...outputs));
            const targetIndex = targets[i].indexOf(1);
            if (predictedIndex === targetIndex) {
                overallCorrect++;
            }
        }
        const overallFitness = (overallCorrect / inputs.length) * 100;

        this.bestNetwork.networks = this.bestNetworks;
        this.bestNetwork.fitness = overallFitness;

        return { fitness: this.bestNetwork.fitness, structuralChange: this.hasStructuralChange };
    }

    evolveIndividually(inputs, targets, pruneZeroWeights) {
         // Evolve each population independently
        for (let i = 0; i < this.outputSize; i++) {
            const population = this.populations[i];

            for (const individual of population) {
                this.calculateFitnessForOne(individual, inputs, targets, i);
            }

            population.sort((a, b) => b.fitness - a.fitness);

            const bestIndividualFitness = this.bestNetworks[i].fitness || 0;
            if (population[0].fitness >= bestIndividualFitness) {
                const oldStructure = JSON.stringify({ n: Array.from(this.bestNetworks[i].neurons.keys()), c: Array.from(this.bestNetworks[i].connections.keys()) });
                this.bestNetworks[i] = population[0].network.clone();
                this.bestNetworks[i].fitness = population[0].fitness; // Store fitness on the network object
                const newStructure = JSON.stringify({ n: Array.from(this.bestNetworks[i].neurons.keys()), c: Array.from(this.bestNetworks[i].connections.keys()) });
                if (oldStructure !== newStructure) {
                    this.hasStructuralChange = true;
                }
            }

            const nextGeneration = [];
            const elite = population.slice(0, this.eliteSize);
            
            for (const eliteIndividual of elite) {
                nextGeneration.push(eliteIndividual);
                
                const copiesPerElite = 9;
                for (let j = 0; j < copiesPerElite; j++) {
                    const child = { network: eliteIndividual.network.clone(), fitness: 0 };
                    
                    const interpolationFactor = (copiesPerElite > 1) ? j / (copiesPerElite - 1) : 0;
                    const mutationRate = this.minMutationRate + (this.maxMutationRate - this.minMutationRate) * interpolationFactor;
                    
                    child.network.mutate(mutationRate);
                    if (pruneZeroWeights) {
                        child.network.prune();
                    }
                    nextGeneration.push(child);
                }
            }
            this.populations[i] = nextGeneration;
        }
    }

    evolveOverall(inputs, targets, pruneZeroWeights) {
        for (const individual of this.population) {
            this.calculateOverallFitness(individual, inputs, targets);
        }

        this.population.sort((a, b) => b.fitness - a.fitness);

        if (this.population[0].fitness >= (this.bestNetwork.fitness || 0)) {
            // Check for structural changes
            const oldStructures = this.bestNetworks.map(n => JSON.stringify({ n: Array.from(n.neurons.keys()), c: Array.from(n.connections.keys()) }));
            const newStructures = this.population[0].networks.map(n => JSON.stringify({ n: Array.from(n.neurons.keys()), c: Array.from(n.connections.keys()) }));
            if (JSON.stringify(oldStructures) !== JSON.stringify(newStructures)) {
                this.hasStructuralChange = true;
            }
            this.bestNetworks = this.population[0].networks.map(n => n.clone());
        }

        const nextGeneration = [];
        const elite = this.population.slice(0, this.eliteSize);

        for (const eliteIndividual of elite) {
            nextGeneration.push(eliteIndividual);

            const copiesPerElite = 9;
            for (let i = 0; i < copiesPerElite; i++) {
                const child = {
                    networks: eliteIndividual.networks.map(n => n.clone()),
                    fitness: 0
                };

                const interpolationFactor = (copiesPerElite > 1) ? i / (copiesPerElite - 1) : 0;
                const mutationRate = this.minMutationRate + (this.maxMutationRate - this.minMutationRate) * interpolationFactor;
                
                for(const net of child.networks) {
                    net.mutate(mutationRate);
                    if (pruneZeroWeights) {
                        net.prune();
                    }
                }
                nextGeneration.push(child);
            }
        }
        this.population = nextGeneration;
    }


    feedforward(givenInputs) {
        return this.feedforwardIndividual(this.bestNetworks, givenInputs);
    }
}


import { NN_Backpropagation } from './_nn.js';
import { NN_Convolutional } from './_nn_convolutional.js';
import { NN_darwin as NN_darwin_independent } from './_nn_darwin.js';
import { NN_darwin_shared } from './_nn_darwin_shared.js';
import { LetterGenerator } from './_simulation.js';
import { UIManager, AppState, UICallbacks } from './ui.js';
import { Visualizer } from './visualizer.js';


class App {
    private network!: NN_Backpropagation | NN_Convolutional | NN_darwin_independent | NN_darwin_shared;
    private letterData!: { inputs: number[][]; targets: number[][]; labels:string[] };
    
    // Modules
    private uiManager!: UIManager;
    private visualizer!: Visualizer;
    
    // App State
    private nnType: 'backpropagation' | 'convolutional' | 'darwin' = 'backpropagation';
    private version: number = 1;
    private hiddenLayerCount: number = 1;
    private resolution: number = 16;
    private readonly possibleResolutions = [4, 8, 12, 16];
    private maxLetter: string = 'C';
    private readonly alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split('');
    private letterRotationAngle: number = 0;
    private neighborDistance: number = 3;
    private neuronFillType: 'random' | 'zero' = 'random';
    private pruneZeroWeightNeurons: boolean = false;
    // Conv Layer 1
    private filterCount: number = 8;
    private filterSize: number = 1; // 0=1x1, 1=3x3, 2=5x5...
    private stride: number = 1;
    // Conv Layer 2
    private filterCount2: number = 4;
    private filterSize2: number = 1; 
    private stride2: number = 1;
    // Darwin
    private darwinTopology: 'shared' | 'independent' = 'independent';
    private darwinTrainingMode: 'overall' | 'individual' = 'individual';
    private eliteSize: number = 2;
    private initialConnectionDensity: number = 10;
    private useDevelopmentAid: boolean = false;
    private minMutationRate: number = 0.1;
    private maxMutationRate: number = 0.2;
    private hintShown: boolean = false;
    private totalGenerations: number = 0;
    private isTraining: boolean = false;
    private maxAccuracyDuringTraining: number = 0;
    private trainingCompleted: boolean = false;
    private stepMode: 'auto' | 'step' = 'auto';
    private currentStepIndex: number = 0;
    private currentPopulationIndex: number = 0;
    private autoExpandEnabled: boolean = false;
    private showAllConnections: boolean = false;
    private computationTime: number = 0;
    private trainingStartTime: number = 0;
    private isBenchmarking: boolean = false;

    constructor() {
        console.log("NN startet!");
        
        const canvasContainer = document.getElementById('canvas-container') as HTMLElement;
        if (!canvasContainer) {
            console.error("Canvas container not found!");
            return;
        }

        const callbacks: UICallbacks = {
            onTestClick: () => this.handleTestClick(),
            onTrainClick: () => this.handleTrainClick(),
            onNextStep: () => this.handleNextStep(),
            onApplyChanges: () => {
                this.initializeLetterData();
                this.rebuildNetworkAndScene();
            },
            onDecreaseLayers: () => { if (this.hiddenLayerCount > 0) { this.hiddenLayerCount--; this.updateUI(); }},
            onIncreaseLayers: () => { if (this.hiddenLayerCount < 5) { this.hiddenLayerCount++; this.updateUI(); }},
            onDecreaseRes: () => {
                const currentIndex = this.possibleResolutions.indexOf(this.resolution);
                if (currentIndex > 0) { this.resolution = this.possibleResolutions[currentIndex - 1]; this.updateUI(); }
            },
            onIncreaseRes: () => {
                const currentIndex = this.possibleResolutions.indexOf(this.resolution);
                if (currentIndex < this.possibleResolutions.length - 1) { this.resolution = this.possibleResolutions[currentIndex + 1]; this.updateUI(); }
            },
            onDecreaseLetter: () => {
                const currentIndex = this.alphabet.indexOf(this.maxLetter);
                if (currentIndex > 0) { this.maxLetter = this.alphabet[currentIndex - 1]; this.updateUI(); }
            },
            onIncreaseLetter: () => {
                const currentIndex = this.alphabet.indexOf(this.maxLetter);
                if (currentIndex < this.alphabet.length - 1) { this.maxLetter = this.alphabet[currentIndex + 1]; this.updateUI(); }
            },
            onDecreaseRotation: () => { if (this.letterRotationAngle > 0) { this.letterRotationAngle--; this.updateUI(); }},
            onIncreaseRotation: () => { if (this.letterRotationAngle < 45) { this.letterRotationAngle++; this.updateUI(); }},
            onDecreaseNeighbor: () => { if (this.neighborDistance > 1) { this.neighborDistance--; this.updateUI(); }},
            onIncreaseNeighbor: () => { if (this.neighborDistance < 8) { this.neighborDistance++; this.updateUI(); }},
            onFillChange: (type) => { this.neuronFillType = type; this.updateUI(); },
            onPruneToggle: () => { this.pruneZeroWeightNeurons = !this.pruneZeroWeightNeurons; this.updateUI(); },
            onAlgoChange: (type) => { this.nnType = type; this.updateUI(); },
            // Conv L1
            onDecreaseFilters: () => { if (this.filterCount > 1) { this.filterCount--; this.updateUI(); } },
            onIncreaseFilters: () => { if (this.filterCount < 32) { this.filterCount++; this.updateUI(); } },
            onDecreaseFilterSize: () => { if (this.filterSize > 0) { this.filterSize--; this.updateUI(); } },
            onIncreaseFilterSize: () => { if (this.filterSize < 3) { this.filterSize++; this.updateUI(); } },
            onDecreaseStride: () => { if (this.stride > 1) { this.stride--; this.updateUI(); } },
            onIncreaseStride: () => { if (this.stride < 4) { this.stride++; this.updateUI(); } },
             // Conv L2
            onDecreaseFilters2: () => { if (this.filterCount2 > 1) { this.filterCount2--; this.updateUI(); } },
            onIncreaseFilters2: () => { if (this.filterCount2 < 32) { this.filterCount2++; this.updateUI(); } },
            onDecreaseFilterSize2: () => { if (this.filterSize2 > 0) { this.filterSize2--; this.updateUI(); } },
            onIncreaseFilterSize2: () => { if (this.filterSize2 < 3) { this.filterSize2++; this.updateUI(); } },
            onDecreaseStride2: () => { if (this.stride2 > 1) { this.stride2--; this.updateUI(); } },
            onIncreaseStride2: () => { if (this.stride2 < 4) { this.stride2++; this.updateUI(); } },
            // Darwin
            onTopologyChange: (type) => { this.darwinTopology = type; this.updateUI(); },
            onDarwinTrainingModeChange: (type) => { this.darwinTrainingMode = type; this.updateUI(); this.uiManager.setControlsEnabled(this.getState(), true); },
            onDecreaseElite: () => { if (this.eliteSize > 1) { this.eliteSize--; this.updateUI(); }},
            onIncreaseElite: () => { if (this.eliteSize < 50) { this.eliteSize++; this.updateUI(); }},
            onDensityChange: (value) => { this.initialConnectionDensity = value; this.updateUI(); },
            onDevAidToggle: () => { this.useDevelopmentAid = !this.useDevelopmentAid; this.updateUI(); },
            onMinMutationRateChange: (value) => { this.minMutationRate = value; },
            onMaxMutationRateChange: (value) => { this.maxMutationRate = value; },
            onStepModeChange: (mode) => { this.stepMode = mode; this.updateUI(); },
            onAutoExpandToggle: () => { this.autoExpandEnabled = !this.autoExpandEnabled; this.updateUI(); },
            onShowAllConnectionsToggle: () => {
                this.showAllConnections = !this.showAllConnections;
                this.updateUI();
                this.rebuildNetworkAndScene();
            },
            onFirstInteraction: () => this.handleFirstInteraction(),
            onBenchmarkClick: () => this.uiManager.showBenchmarkModal(true),
            onStartBenchmark: (settings) => this.handleStartBenchmark(settings),
        };

        this.uiManager = new UIManager(callbacks);
        this.visualizer = new Visualizer(canvasContainer, this.handleFirstInteraction.bind(this));
        
        this.initializeLetterData();
        this.rebuildNetworkAndScene();
        
        this.uiManager.showInitialHint();
        this.visualizer.animate();
        
        window.addEventListener('keydown', (event) => {
            if (event.key.toLowerCase() === 'c') {
                this.visualizer.logCameraState();
            }
        });
    }

    private getState(): AppState {
        return {
            nnType: this.nnType,
            hiddenLayerCount: this.hiddenLayerCount,
            resolution: this.resolution,
            possibleResolutions: this.possibleResolutions,
            maxLetter: this.maxLetter,
            alphabet: this.alphabet,
            letterRotationAngle: this.letterRotationAngle,
            neighborDistance: this.neighborDistance,
            neuronFillType: this.neuronFillType,
            pruneZeroWeightNeurons: this.pruneZeroWeightNeurons,
            filterCount: this.filterCount,
            filterSize: this.filterSize,
            stride: this.stride,
            filterCount2: this.filterCount2,
            filterSize2: this.filterSize2,
            stride2: this.stride2,
            darwinTopology: this.darwinTopology,
            darwinTrainingMode: this.darwinTrainingMode,
            eliteSize: this.eliteSize,
            initialConnectionDensity: this.initialConnectionDensity,
            useDevelopmentAid: this.useDevelopmentAid,
            minMutationRate: this.minMutationRate,
            maxMutationRate: this.maxMutationRate,
            stepMode: this.stepMode,
            autoExpandEnabled: this.autoExpandEnabled,
            isTraining: this.isTraining,
            totalGenerations: this.totalGenerations,
            showAllConnections: this.showAllConnections,
            computationTime: this.computationTime,
        };
    }

    private updateUI(): void {
        this.uiManager.updateSpans(this.getState());
        this.uiManager.updateToggleButtons(this.getState());
        this.handleStepModeAvailability();
    }
    
    private initializeLetterData(): void {
        const letterGenerator = new LetterGenerator(this.resolution, this.resolution);
        const lettersToGenerate = this.alphabet.slice(0, this.alphabet.indexOf(this.maxLetter) + 1);
        this.letterData = letterGenerator.generate(400, lettersToGenerate, this.letterRotationAngle);
    }
    
    private rebuildNetworkAndScene(forBenchmark = false): void {
        this.version++;
        this.totalGenerations = 0;
        this.computationTime = 0;
        
        if (!forBenchmark) {
            this.visualizer.clearScene();
        }

        const inputSize = this.resolution * this.resolution;
        const outputSize = this.alphabet.indexOf(this.maxLetter) + 1;
        
        const architecture = []; // Holds sizes of DENSE layers only
        const convLayersConfig = [];

        if (this.nnType === 'convolutional') {
            let lastConvOutDim = this.resolution;
            let lastConvFilterCount = 1;

            // Conv Layer 1
            if (this.hiddenLayerCount >= 1) {
                const filterDim1 = this.filterSize * 2 + 1;
                const outDim1 = Math.floor((lastConvOutDim - filterDim1) / this.stride) + 1;
                if (outDim1 < 1) { console.error("Conv Layer 1 output dimension is less than 1!"); return; }
                
                convLayersConfig.push({
                    filterCount: this.filterCount,
                    filterSize: this.filterSize,
                    stride: this.stride,
                    inputResolution: lastConvOutDim,
                    inputFilterCount: lastConvFilterCount
                });
                lastConvOutDim = outDim1;
                lastConvFilterCount = this.filterCount;
            }

            // Conv Layer 2
            if (this.hiddenLayerCount >= 2) {
                const filterDim2 = this.filterSize2 * 2 + 1;
                const outDim2 = Math.floor((lastConvOutDim - filterDim2) / this.stride2) + 1;
                if (outDim2 < 1) { console.error("Conv Layer 2 output dimension is less than 1!"); return; }

                convLayersConfig.push({
                    filterCount: this.filterCount2,
                    filterSize: this.filterSize2,
                    stride: this.stride2,
                    inputResolution: lastConvOutDim,
                    inputFilterCount: lastConvFilterCount
                });
                lastConvOutDim = outDim2;
                lastConvFilterCount = this.filterCount2;
            }
            
            const firstDenseInputSize = lastConvOutDim * lastConvOutDim * lastConvFilterCount;
            architecture.push(firstDenseInputSize);

            // Add remaining dense hidden layers
            const denseHiddenLayersToAdd = this.hiddenLayerCount - convLayersConfig.length;
            let currentLayerSize = firstDenseInputSize;
            for (let i = 0; i < denseHiddenLayersToAdd; i++) {
                if (currentLayerSize <= 1) break;
                currentLayerSize = Math.floor(currentLayerSize / 2);
                if (currentLayerSize < 1) currentLayerSize = 1;
                architecture.push(currentLayerSize);
            }
        } else { // For Backprop and Darwin, architecture is simpler
            architecture.push(inputSize);
            if(this.hiddenLayerCount > 0) {
                 let currentLayerSize = Math.floor(inputSize / 2);
                 if (currentLayerSize < 1 && inputSize > 0) currentLayerSize = 1;
                 architecture.push(currentLayerSize);
                
                for (let i = 1; i < this.hiddenLayerCount; i++) {
                    currentLayerSize = Math.floor(currentLayerSize / 2);
                    if (currentLayerSize < 1) currentLayerSize = 1;
                    architecture.push(currentLayerSize);
                }
            }
        }
        architecture.push(outputSize);
        
        if (this.nnType === 'darwin') {
            const darwinOptions = {
                eliteSize: this.eliteSize,
                hiddenLayerCount: this.hiddenLayerCount,
                fillType: this.neuronFillType,
                initialConnectionDensity: this.initialConnectionDensity / 100,
                useDevelopmentAid: this.useDevelopmentAid,
                minMutationRate: this.minMutationRate,
                maxMutationRate: this.maxMutationRate,
                trainingMode: this.darwinTrainingMode,
                neighborDistance: this.neighborDistance,
            };
            if (this.darwinTopology === 'shared') {
                this.network = new NN_darwin_shared(architecture, darwinOptions);
            } else { // independent
                this.network = new NN_darwin_independent(architecture, darwinOptions);
            }
        } else if (this.nnType === 'convolutional') {
            const finalArchitecture = architecture.filter(size => size > 0);
            this.network = new NN_Convolutional(finalArchitecture, { convLayers: convLayersConfig }, this.neuronFillType);
        } else { // backpropagation
            this.network = new NN_Backpropagation(architecture, this.neighborDistance, this.neuronFillType);
        }
        
        if (!forBenchmark) {
            this.updateUI();
            this.uiManager.setControlsEnabled(this.getState(), true);
            this.visualizer.buildVisuals(this.network, this.nnType, this.darwinTopology, this.letterData, this.resolution, this.showAllConnections);
            
            const initialAccuracy = this.calculateAccuracy();
            this.maxAccuracyDuringTraining = initialAccuracy;
            this.uiManager.updateAccuracy(initialAccuracy);
            
            this.showPredictionForSample('test', "Bereit. Beispiel:");
        }
    }

    private handleStepModeAvailability(): void {
        const isStepModeAvailable = this.nnType === 'darwin' && 
                                    (this.darwinTopology === 'shared' || 
                                     (this.darwinTopology === 'independent' && this.darwinTrainingMode === 'individual'));
        if (!isStepModeAvailable && this.stepMode === 'step') {
            this.stepMode = 'auto'; // Revert to auto if step mode becomes unavailable
            this.updateUI();
        }
    }
    
    private handleFirstInteraction(): void {
        if (this.hintShown) return; 
        this.uiManager.hideInitialHint();
        this.hintShown = true;
    }

    private calculateAccuracy(): number {
        const { inputs, targets } = this.letterData;
        let correctPredictions = 0;
        
        const numClassesToTest = this.alphabet.indexOf(this.maxLetter) + 1;
        let samplesConsidered = 0;

        for (let i = 0; i < inputs.length; i++) {
            const targetIndex = targets[i].indexOf(1);
            
            // Only consider samples for letters the network is supposed to know
            if (targetIndex < numClassesToTest) {
                samplesConsidered++;
                const outputs = this.network.feedforward(inputs[i]);
                const predictedIndex = outputs.indexOf(Math.max(...outputs));
                if (predictedIndex === targetIndex) {
                    correctPredictions++;
                }
            }
        }
        return samplesConsidered > 0 ? (correctPredictions / samplesConsidered) * 100 : 0;
    }

    private showPredictionForSample(context: 'test' | 'training', textPrefix: string = ''): void {
        const { inputs, targets, labels } = this.letterData;
        const testIndex = Math.floor(Math.random() * inputs.length);
        
        const currentInputs = inputs[testIndex];
        const currentTarget = targets[testIndex];
        
        const outputs = this.network.feedforward(currentInputs);
        const predictedIndex = outputs.indexOf(Math.max(...outputs));
        const targetIndex = currentTarget.indexOf(1);
        
        const predictedLetter = this.alphabet[predictedIndex] || '?';
        const targetLetter = labels[targetIndex];
        
        let infoText = textPrefix;
        if (context === 'test') {
            infoText += `Vorhersage: ${predictedLetter} (Ziel: ${targetLetter})`;
        } else {
             infoText += `Beispiel: ${predictedLetter} (Ziel: ${targetLetter})`;
        }
        this.uiManager.updateTrainingInfo(infoText);
        this.visualizer.updateVisuals(this.network, this.nnType, currentInputs);
    }
    
    private handleTestClick(): void {
        if (this.isTraining || this.isBenchmarking) return;
        this.showPredictionForSample('test', 'Test: ');
    }
    
    private handleTrainClick(): void {
        if (this.isTraining) {
            this.isTraining = false;
            if (this.nnType === 'darwin' && this.stepMode === 'step') {
                this.uiManager.resetUIafterTraining("Training gestoppt.", () => {
                    this.showPredictionForSample('test', "Training gestoppt. Beispiel:");
                    this.uiManager.setControlsEnabled(this.getState(), true);
                });
            } else {
                this.uiManager.setTrainingButtonState('stopping');
            }
        } else {
            if (this.isBenchmarking) return;
            this.isTraining = true;
            this.trainingStartTime = performance.now();
            this.train();
        }
    }

    private async train(): Promise<void> {
        this.trainingCompleted = false;
        this.maxAccuracyDuringTraining = this.calculateAccuracy();

        const isDarwinSelected = this.nnType === 'darwin';
        const isDarwinLoaded = this.network instanceof NN_darwin_independent || this.network instanceof NN_darwin_shared;
        if (isDarwinSelected !== isDarwinLoaded) {
            this.uiManager.updateTrainingInfo("Bitte zuerst 'OK' klicken, um die Änderungen zu übernehmen.");
            this.isTraining = false;
            return;
        }

        this.uiManager.setControlsEnabled(this.getState(), false);
        this.uiManager.setTrainingButtonState('training');

        if (this.nnType === 'darwin') {
            if (this.stepMode === 'step') {
                this.uiManager.showNextStepButton(true);
                this.startStepTraining();
                return;
            } else {
                await this.trainDarwinAuto();
            }
        } else {
            await this.trainBackpropagation();
        }
        
        this.uiManager.updateAccuracy(this.calculateAccuracy());
        const message = this.trainingCompleted ? "Training abgeschlossen" : "Training gestoppt";
        this.uiManager.resetUIafterTraining(message, () => {
            this.showPredictionForSample('test', `${message}! Beispiel: `);
            this.uiManager.setControlsEnabled(this.getState(), true);
        });
    }

    private async handleTrainingCompletion(): Promise<boolean> { // returns true if training should continue
        if (!this.autoExpandEnabled) {
            this.trainingCompleted = true;
            this.isTraining = false;
            return false;
        }

        const currentIndex = this.alphabet.indexOf(this.maxLetter);
        if (currentIndex >= this.alphabet.length - 1) {
            this.uiManager.updateTrainingInfo("Alle Buchstaben gelernt! Training abgeschlossen.");
            this.trainingCompleted = true;
            this.isTraining = false;
            return false;
        }

        this.uiManager.updateTrainingInfo(`Lernziel erreicht! Erweitere für Buchstaben '${this.alphabet[currentIndex + 1]}'...`);
        this.uiManager.setTrainingButtonState('stopping'); // Briefly disable stop button
        await new Promise(resolve => setTimeout(resolve, 1500));

        this.maxLetter = this.alphabet[currentIndex + 1];
        
        this.initializeLetterData();

        if (this.network instanceof NN_Backpropagation || this.network instanceof NN_Convolutional) {
            this.network.addOutputNeuron(this.neuronFillType);
        } else if (this.network instanceof NN_darwin_shared) {
            this.network.population.forEach(individual => individual.network.addOutputNeuron(this.neuronFillType));
            this.network.bestNetwork.network.addOutputNeuron(this.neuronFillType);
            this.network.bestNetwork.fitness = 0;
        } else if (this.network instanceof NN_darwin_independent) {
            (this.network as NN_darwin_independent).addOutputPopulation(this.neuronFillType);
            this.network.bestNetwork.fitness = 0;
        }

        this.visualizer.clearScene();
        this.visualizer.buildVisuals(this.network, this.nnType, this.darwinTopology, this.letterData, this.resolution, this.showAllConnections);
        
        this.maxAccuracyDuringTraining = this.calculateAccuracy();
        this.updateUI();
        this.uiManager.updateAccuracy(this.maxAccuracyDuringTraining);
        this.uiManager.setTrainingButtonState('training');
        this.showPredictionForSample('training', `Training für '${this.maxLetter}' gestartet. `);

        return true; // Signal to continue training
    }

    private async trainBackpropagation(): Promise<void> {
        const learningRate = 0.01;
        let { inputs, targets } = this.letterData;

        while(this.isTraining) {
            const numClassesForTraining = this.alphabet.indexOf(this.maxLetter) + 1;

            if (this.visualizer.getIsCameraInteracting()) {
                await new Promise(resolve => requestAnimationFrame(resolve));
                continue;
            }

            this.totalGenerations++;
            this.computationTime = (performance.now() - this.trainingStartTime) / 1000;
            const trainingSet = inputs.map((inp, idx) => ({input: inp, target: targets[idx]}));
            trainingSet.sort(() => Math.random() - 0.5);

            for(const sample of trainingSet) {
                const targetIndex = sample.target.indexOf(1);
                if (targetIndex < numClassesForTraining) {
                    const truncatedTarget = sample.target.slice(0, numClassesForTraining);
                    (this.network as NN_Backpropagation | NN_Convolutional).train(sample.input, truncatedTarget, learningRate);
                }
            }
            
            const accuracy = this.calculateAccuracy();
            this.updateUI();

            if (accuracy > this.maxAccuracyDuringTraining) {
                this.maxAccuracyDuringTraining = accuracy;
                this.showPredictionForSample('training', `Neue Bestleistung: ${this.maxAccuracyDuringTraining.toFixed(1)}%! `);
            } 
            
            this.uiManager.updateAccuracy(this.maxAccuracyDuringTraining);
            
            if (accuracy >= 99) {
                if (!(await this.handleTrainingCompletion())) {
                    break;
                }
                ({ inputs, targets } = this.letterData); // Re-assign after potential expansion
            }
            await new Promise(resolve => setTimeout(resolve, 0));
        }
    }
    
    private async trainDarwinAuto(): Promise<void> {
        let { inputs, targets } = this.letterData;
        
        while(this.isTraining) {
            const numClassesForTraining = this.alphabet.indexOf(this.maxLetter) + 1;
            const filteredInputs = [];
            const filteredTargets = [];
            for (let i = 0; i < inputs.length; i++) {
                const targetIndex = targets[i].indexOf(1);
                if (targetIndex < numClassesForTraining) {
                    filteredInputs.push(inputs[i]);
                    filteredTargets.push(targets[i].slice(0, numClassesForTraining));
                }
            }

            if (this.visualizer.getIsCameraInteracting()) {
                await new Promise(resolve => requestAnimationFrame(resolve));
                continue;
            }

            this.totalGenerations++;
            this.computationTime = (performance.now() - this.trainingStartTime) / 1000;
            const darwinNet = this.network as NN_darwin_independent | NN_darwin_shared;
            const result = darwinNet.evolve(filteredInputs, filteredTargets, this.pruneZeroWeightNeurons);
            
            this.updateUI();

            if (result.structuralChange) {
                this.visualizer.clearScene();
                this.visualizer.buildVisuals(this.network, this.nnType, this.darwinTopology, this.letterData, this.resolution, this.showAllConnections);
            }

            if (result.fitness > this.maxAccuracyDuringTraining) {
                this.maxAccuracyDuringTraining = result.fitness;
                this.showPredictionForSample('training', `Neue Bestleistung: ${this.maxAccuracyDuringTraining.toFixed(1)}%! `);
            } else {
                const testIndex = Math.floor(Math.random() * inputs.length);
                this.network.feedforward(inputs[testIndex]);
                this.visualizer.updateVisuals(this.network, this.nnType, inputs[testIndex]);
            }
            
            this.uiManager.updateAccuracy(this.maxAccuracyDuringTraining);

            if (result.fitness >= 99) {
                if (!(await this.handleTrainingCompletion())) {
                    break;
                }
                ({ inputs, targets } = this.letterData); // Re-assign after potential expansion
            }
            await new Promise(resolve => requestAnimationFrame(resolve));
        }
    }

    private startStepTraining(): void {
        this.currentStepIndex = 0;
        this.currentPopulationIndex = 0;
        this.uiManager.updateTrainingInfo(`Generation ${this.totalGenerations + 1}, Output 1, Netzwerk 1...`);
        this.processSingleNetworkStep();
    }
    
    private handleNextStep(): void {
        if (!this.isTraining) return;
    
        if (this.network instanceof NN_darwin_independent) {
            this.currentStepIndex++;
            const currentPop = this.network.populations[this.currentPopulationIndex];
            if (this.currentStepIndex >= currentPop.length) {
                this.currentStepIndex = 0;
                this.currentPopulationIndex++;
                if (this.currentPopulationIndex >= this.network.populations.length) {
                    this.triggerEvolutionStep();
                } else {
                    this.processSingleNetworkStep();
                }
            } else {
                this.processSingleNetworkStep();
            }
        } else if (this.network instanceof NN_darwin_shared) {
            this.currentStepIndex++;
            if (this.currentStepIndex >= this.network.population.length) {
                this.triggerEvolutionStep();
            } else {
                this.processSingleNetworkStep();
            }
        }
    }

    private async triggerEvolutionStep(): Promise<void> {
        this.uiManager.updateTrainingInfo(`Generation ${this.totalGenerations + 1} bewertet. Entwickle nächste Generation...`);
        document.getElementById('nextStepBtn')!.setAttribute('disabled', 'true');

        await new Promise(resolve => setTimeout(resolve, 50));

        this.totalGenerations++;
        this.computationTime = (performance.now() - this.trainingStartTime) / 1000;
        let { inputs, targets } = this.letterData;
        
        const numClassesForTraining = this.alphabet.indexOf(this.maxLetter) + 1;
        const filteredInputs = [];
        const filteredTargets = [];
        for (let i = 0; i < inputs.length; i++) {
            const targetIndex = targets[i].indexOf(1);
            if (targetIndex < numClassesForTraining) {
                filteredInputs.push(inputs[i]);
                filteredTargets.push(targets[i].slice(0, numClassesForTraining));
            }
        }
        
        const result = (this.network as NN_darwin_independent | NN_darwin_shared).evolve(filteredInputs, filteredTargets, this.pruneZeroWeightNeurons);

        if (result.fitness > this.maxAccuracyDuringTraining) {
            this.maxAccuracyDuringTraining = result.fitness;
            this.uiManager.updateAccuracy(this.maxAccuracyDuringTraining);
        }

        if (result.fitness >= 99) {
            if (!(await this.handleTrainingCompletion())) {
                // Training should stop (all letters learned or auto-expand is off)
                this.uiManager.resetUIafterTraining("Training abgeschlossen", () => {
                    this.showPredictionForSample('test', `Training abgeschlossen! Beispiel: `);
                    this.uiManager.setControlsEnabled(this.getState(), true);
                });
                return; // Exit here, don't proceed to next step
            }
            // Training continues with the next letter
            ({ inputs, targets } = this.letterData);
        }

        this.updateUI();
        this.currentStepIndex = 0;
        this.currentPopulationIndex = 0;
        this.processSingleNetworkStep();
        document.getElementById('nextStepBtn')!.removeAttribute('disabled');
    }
    
    private processSingleNetworkStep(): void {
        const { inputs, targets } = this.letterData;
        this.visualizer.clearScene();
        const testIndex = Math.floor(Math.random() * inputs.length);
        const currentInputs = inputs[testIndex];
        
        const numClassesForTraining = this.alphabet.indexOf(this.maxLetter) + 1;
        const filteredInputs = [];
        const filteredTargets = [];
        for (let i = 0; i < inputs.length; i++) {
            const targetIndex = targets[i].indexOf(1);
            if (targetIndex < numClassesForTraining) {
                filteredInputs.push(inputs[i]);
                filteredTargets.push(targets[i].slice(0, numClassesForTraining));
            }
        }

        if(this.network instanceof NN_darwin_independent) {
            const currentIndividual = this.network.populations[this.currentPopulationIndex][this.currentStepIndex];
            this.network.calculateFitnessForOne(currentIndividual, filteredInputs, filteredTargets, this.currentPopulationIndex);
            const popCount = this.network.populations.length;
            const totalInPop = this.network.populations[this.currentPopulationIndex].length;
            this.uiManager.updateTrainingInfo(`Gen ${this.totalGenerations + 1}, Out ${this.currentPopulationIndex + 1}/${popCount}, Netz ${this.currentStepIndex + 1}/${totalInPop}, Fit: ${currentIndividual.fitness.toFixed(1)}%`);

            const individualForDisplay = { networks: [currentIndividual.network] };
            this.visualizer.buildVisuals({ bestNetwork: individualForDisplay } as any, this.nnType, this.darwinTopology, this.letterData, this.resolution, this.showAllConnections);
            currentIndividual.network.feedforward(currentInputs);
            this.visualizer.updateVisuals(this.network, this.nnType, currentInputs, individualForDisplay);

        } else if (this.network instanceof NN_darwin_shared) {
            const currentIndividual = this.network.population[this.currentStepIndex];
            this.network.calculateFitness(currentIndividual, filteredInputs, filteredTargets);
            this.uiManager.updateTrainingInfo(`Gen ${this.totalGenerations + 1}, Netz ${this.currentStepIndex + 1}/${this.network.population.length}, Fitness: ${currentIndividual.fitness.toFixed(1)}%`);
            
            this.visualizer.buildVisuals({ bestNetwork: currentIndividual } as any, this.nnType, this.darwinTopology, this.letterData, this.resolution, this.showAllConnections);
            this.network.feedforwardIndividual(currentIndividual.network, currentInputs);
            this.visualizer.updateVisuals(this.network, this.nnType, currentInputs, currentIndividual);
        }
    }

    private async handleStartBenchmark(settings: {
        filterCountStart: number,
        filterCountEnd: number,
        runs: number,
        scenarios: {
            s31: boolean;
            s32: boolean;
            s51: boolean;
            s52: boolean;
        }
    }): Promise<void> {
        if (this.isTraining || this.isBenchmarking) return;

        this.isBenchmarking = true;
        this.uiManager.setControlsEnabled(this.getState(), false);
        this.uiManager.setBenchmarkControlsEnabled(false);
        this.uiManager.updateBenchmarkProgress('Benchmark wird vorbereitet...');
        
        this.uiManager.renderBenchmarkChart({ datasets: [] });

        const originalFilterCount = this.filterCount;
        const originalFilterSize = this.filterSize;
        const originalStride = this.stride;

        this.initializeLetterData();
        
        const scenariosToTest: { filterSize: number; stride: number; key: string }[] = [];
        if (settings.scenarios.s31) scenariosToTest.push({ filterSize: 1, stride: 1, key: '1-1' }); // 3x3, S1
        if (settings.scenarios.s32) scenariosToTest.push({ filterSize: 1, stride: 2, key: '1-2' }); // 3x3, S2
        if (settings.scenarios.s51) scenariosToTest.push({ filterSize: 2, stride: 1, key: '2-1' }); // 5x5, S1
        if (settings.scenarios.s52) scenariosToTest.push({ filterSize: 2, stride: 2, key: '2-2' }); // 5x5, S2

        if (scenariosToTest.length === 0) {
            this.uiManager.updateBenchmarkProgress('Kein Szenario ausgewählt. Benchmark abgebrochen.');
            this.isBenchmarking = false;
            this.uiManager.setControlsEnabled(this.getState(), true);
            this.uiManager.setBenchmarkControlsEnabled(true);
            return;
        }

        const results: { [key: string]: { filterCount: number; times: number[] }[] } = {};
        
        const totalRuns = (settings.filterCountEnd - settings.filterCountStart + 1) * settings.runs * scenariosToTest.length;
        let completedRuns = 0;
        
        for (const scenario of scenariosToTest) {
            if (!this.isBenchmarking) break;
            this.stride = scenario.stride;
            this.filterSize = scenario.filterSize;
            const filterDim = this.filterSize * 2 + 1;
            const key = scenario.key;
            if (!results[key]) {
                results[key] = [];
            }

            for (let fc = settings.filterCountStart; fc <= settings.filterCountEnd; fc += 1) {
                if (!this.isBenchmarking) break;
                
                this.filterCount = fc;
                
                let currentResultForConfig = results[key].find(r => r.filterCount === fc);
                if (!currentResultForConfig) {
                    currentResultForConfig = { filterCount: fc, times: [] };
                    results[key].push(currentResultForConfig);
                }

                for (let run = 0; run < settings.runs; run++) {
                    if (!this.isBenchmarking) break;
                    completedRuns++;
                    this.uiManager.updateBenchmarkProgress(`[${completedRuns}/${totalRuns}] Lauf ${run + 1}/${settings.runs} für ${fc} Filter (${filterDim}x${filterDim}, Schritt ${scenario.stride})...`);
                    await new Promise(resolve => requestAnimationFrame(resolve));

                    this.rebuildNetworkAndScene(true);
                    const time = await this.runSingleTrainingForBenchmark(99);
                    
                    if (time !== null) {
                        currentResultForConfig.times.push(time);
                    } else {
                         this.uiManager.updateBenchmarkProgress(`[${completedRuns}/${totalRuns}] Lauf ${run + 1} für ${fc} Filter abgebrochen (Zeitlimit).`);
                    }
                    
                    const datasets = [];
                    const colors: { [key: string]: { point: string, line: string } } = {
                        '1-1': { point: 'rgba(3, 218, 198, 0.7)', line: '#03dac6' }, // Turquoise
                        '1-2': { point: 'rgba(0, 123, 255, 0.7)', line: '#007bff' }, // Blue
                        '2-1': { point: 'rgba(255, 180, 0, 0.7)', line: '#ffb400' }, // Amber/Yellow
                        '2-2': { point: 'rgba(220, 53, 69, 0.7)', line: '#dc3545' }  // Red
                    };
                    
                    const allPossibleScenarios = [
                        { fs: 1, str: 1, key: '1-1' },
                        { fs: 1, str: 2, key: '1-2' },
                        { fs: 2, str: 1, key: '2-1' },
                        { fs: 2, str: 2, key: '2-2' }
                    ];

                    for (const currentScenario of allPossibleScenarios) {
                        const { fs: currentFs, str: currentStr, key: currentKey } = currentScenario;
                        const sizeDim = (currentFs * 2 + 1);
                        const configResults = results[currentKey];
                        if (!configResults || configResults.length === 0) continue;

                        const scatterData: {x: number, y: number}[] = [];
                        configResults.forEach(r => {
                            r.times.forEach(time => {
                                scatterData.push({ x: r.filterCount, y: time });
                            });
                        });

                        const lineData = configResults
                            .filter(r => r.times.length > 0)
                            .map(r => {
                                const sum = r.times.reduce((a, b) => a + b, 0);
                                return { x: r.filterCount, y: sum / r.times.length };
                            })
                            .sort((a,b) => a.x - b.x);
                        
                        datasets.push({
                            type: 'scatter',
                            label: `Einzeldurchlauf ${sizeDim}x${sizeDim} S${currentStr}`,
                            data: scatterData,
                            backgroundColor: colors[currentKey].point,
                            pointRadius: 5,
                            pointHoverRadius: 7
                        });
                        datasets.push({
                            type: 'line',
                            label: `Durchschnitt ${sizeDim}x${sizeDim} S${currentStr}`,
                            data: lineData,
                            borderColor: colors[currentKey].line,
                            backgroundColor: colors[currentKey].line,
                            fill: false,
                            tension: 0.1,
                            borderWidth: 3,
                        });
                    }

                    this.uiManager.renderBenchmarkChart({ datasets });
                }
            }
        }


        this.uiManager.updateBenchmarkProgress('Benchmark abgeschlossen.');
        
        // Restore original settings
        this.filterCount = originalFilterCount;
        this.filterSize = originalFilterSize;
        this.stride = originalStride;
        this.rebuildNetworkAndScene();
        
        this.isBenchmarking = false;
        this.uiManager.setControlsEnabled(this.getState(), true);
        this.uiManager.setBenchmarkControlsEnabled(true);
    }

    private async runSingleTrainingForBenchmark(stopAccuracy: number): Promise<number | null> {
        const startTime = performance.now();
        const learningRate = 0.01;
        const maxTime = 120000; // 2 minute timeout per run
        let keepTraining = true;
        
        const { inputs, targets } = this.letterData;

        while(keepTraining) {
            if (performance.now() - startTime > maxTime) return null; // Timeout

            const trainingSet = inputs.map((inp, idx) => ({input: inp, target: targets[idx]}));
            trainingSet.sort(() => Math.random() - 0.5);

            for(const sample of trainingSet) {
                (this.network as NN_Convolutional).train(sample.input, sample.target, learningRate);
            }
            
            const accuracy = this.calculateAccuracy();
            if (accuracy >= stopAccuracy) {
                keepTraining = false;
            }
            await new Promise(resolve => setTimeout(resolve, 0));
        }
        
        return (performance.now() - startTime) / 1000.0;
    }
}

new App();
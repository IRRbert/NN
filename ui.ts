import { Chart } from 'chart.js/auto';

export interface AppState {
    nnType: 'backpropagation' | 'convolutional' | 'darwin';
    hiddenLayerCount: number;
    resolution: number;
    possibleResolutions: number[];
    maxLetter: string;
    alphabet: string[];
    letterRotationAngle: number;
    neighborDistance: number;
    neuronFillType: 'random' | 'zero';
    pruneZeroWeightNeurons: boolean;
    // Conv Layer 1
    filterCount: number;
    filterSize: number;
    stride: number;
    // Conv Layer 2
    filterCount2: number;
    filterSize2: number;
    stride2: number;
    // Darwin
    darwinTopology: 'shared' | 'independent';
    darwinTrainingMode: 'overall' | 'individual';
    eliteSize: number;
    initialConnectionDensity: number;
    useDevelopmentAid: boolean;
    minMutationRate: number;
    maxMutationRate: number;
    stepMode: 'auto' | 'step';
    autoExpandEnabled: boolean;
    isTraining: boolean;
    totalGenerations: number;
    showAllConnections: boolean;
    computationTime: number;
}

export interface UICallbacks {
    onTestClick: () => void;
    onTrainClick: () => void;
    onNextStep: () => void;
    onApplyChanges: () => void;
    onDecreaseLayers: () => void;
    onIncreaseLayers: () => void;
    onDecreaseRes: () => void;
    onIncreaseRes: () => void;
    onDecreaseLetter: () => void;
    onIncreaseLetter: () => void;
    onDecreaseRotation: () => void;
    onIncreaseRotation: () => void;
    onDecreaseNeighbor: () => void;
    onIncreaseNeighbor: () => void;
    onFillChange: (type: 'random' | 'zero') => void;
    onAlgoChange: (type: 'backpropagation' | 'convolutional' | 'darwin') => void;
    onPruneToggle: () => void;
    // Conv Layer 1
    onDecreaseFilters: () => void;
    onIncreaseFilters: () => void;
    onDecreaseFilterSize: () => void;
    onIncreaseFilterSize: () => void;
    onDecreaseStride: () => void;
    onIncreaseStride: () => void;
    // Conv Layer 2
    onDecreaseFilters2: () => void;
    onIncreaseFilters2: () => void;
    onDecreaseFilterSize2: () => void;
    onIncreaseFilterSize2: () => void;
    onDecreaseStride2: () => void;
    onIncreaseStride2: () => void;
    // Darwin
    onTopologyChange: (type: 'shared' | 'independent') => void;
    onDarwinTrainingModeChange: (type: 'overall' | 'individual') => void;
    onDecreaseElite: () => void;
    onIncreaseElite: () => void;
    onDensityChange: (value: number) => void;
    onDevAidToggle: () => void;
    onMinMutationRateChange: (value: number) => void;
    onMaxMutationRateChange: (value: number) => void;
    onStepModeChange: (mode: 'auto' | 'step') => void;
    onAutoExpandToggle: () => void;
    onShowAllConnectionsToggle: () => void;
    onFirstInteraction: () => void;
    onBenchmarkClick: () => void;
    onStartBenchmark: (settings: { 
        filterCountStart: number, 
        filterCountEnd: number, 
        runs: number,
        scenarios: {
            s31: boolean;
            s32: boolean;
            s51: boolean;
            s52: boolean;
        }
    }) => void;
}

export class UIManager {
    // UI Elements
    private testBtn!: HTMLButtonElement;
    private trainBtn!: HTMLButtonElement;
    private nextStepBtn!: HTMLButtonElement;
    private applyChangesBtn!: HTMLButtonElement;
    private trainingInfo!: HTMLElement;
    private accuracySpan!: HTMLElement;
    private generationsSpan!: HTMLElement;
    private computationTimeSpan!: HTMLElement;
    // Arch
    private decreaseLayersBtn!: HTMLButtonElement;
    private increaseLayersBtn!: HTMLButtonElement;
    private hiddenLayerCountSpan!: HTMLElement;
    private decreaseResBtn!: HTMLButtonElement;
    private increaseResBtn!: HTMLButtonElement;
    private resolutionSpan!: HTMLElement;
    private decreaseLetterBtn!: HTMLButtonElement;
    private increaseLetterBtn!: HTMLButtonElement;
    private maxLetterSpan!: HTMLElement;
    private decreaseRotationBtn!: HTMLButtonElement;
    private increaseRotationBtn!: HTMLButtonElement;
    private rotationSpan!: HTMLElement;
    private decreaseNeighborBtn!: HTMLButtonElement;
    private increaseNeighborBtn!: HTMLButtonElement;
    private neighborDistanceSpan!: HTMLElement;
    private fillRandomBtn!: HTMLButtonElement;
    private fillZeroBtn!: HTMLButtonElement;
    private pruneBtn!: HTMLButtonElement;
    // Algo
    private algoBackpropagationBtn!: HTMLButtonElement;
    private algoConvolutionalBtn!: HTMLButtonElement;
    private algoDarwinBtn!: HTMLButtonElement;
    private convolutionalParams!: HTMLElement;
    private darwinParams!: HTMLElement;
    // Conv Layer 1
    private decreaseFiltersBtn!: HTMLButtonElement;
    private increaseFiltersBtn!: HTMLButtonElement;
    private filterCountSpan!: HTMLElement;
    private decreaseFilterSizeBtn!: HTMLButtonElement;
    private increaseFilterSizeBtn!: HTMLButtonElement;
    private filterSizeSpan!: HTMLElement;
    private decreaseStrideBtn!: HTMLButtonElement;
    private increaseStrideBtn!: HTMLButtonElement;
    private strideSpan!: HTMLElement;
    // Conv Layer 2
    private convLayer2Params!: HTMLElement;
    private decreaseFiltersBtn2!: HTMLButtonElement;
    private increaseFiltersBtn2!: HTMLButtonElement;
    private filterCountSpan2!: HTMLElement;
    private decreaseFilterSizeBtn2!: HTMLButtonElement;
    private increaseFilterSizeBtn2!: HTMLButtonElement;
    private filterSizeSpan2!: HTMLElement;
    private decreaseStrideBtn2!: HTMLButtonElement;
    private increaseStrideBtn2!: HTMLButtonElement;
    private strideSpan2!: HTMLElement;
    // Darwin
    private topologySharedBtn!: HTMLButtonElement;
    private topologyIndependentBtn!: HTMLButtonElement;
    private darwinTrainingSelectorGroup!: HTMLElement;
    private trainingOverallBtn!: HTMLButtonElement;
    private trainingIndividualBtn!: HTMLButtonElement;
    private decreaseEliteBtn!: HTMLButtonElement;
    private increaseEliteBtn!: HTMLButtonElement;
    private eliteSpan!: HTMLElement;
    private densitySlider!: HTMLInputElement;
    private densitySpan!: HTMLElement;
    private devAidBtn!: HTMLButtonElement;
    private minMutationRateInput!: HTMLInputElement;
    private maxMutationRateInput!: HTMLInputElement;
    // Actions
    private modeAutoBtn!: HTMLButtonElement;
    private modeStepBtn!: HTMLButtonElement;
    private autoExpandBtn!: HTMLButtonElement;
    private benchmarkBtn!: HTMLButtonElement;
    // Graphics
    private showAllConnectionsBtn!: HTMLButtonElement;
    // Benchmark Modal
    private benchmarkModal!: HTMLElement;
    private benchmarkCloseBtn!: HTMLElement;
    private filterCountStartInput!: HTMLInputElement;
    private filterCountEndInput!: HTMLInputElement;
    private runsPerSettingInput!: HTMLInputElement;
    private benchmarkScenario3s1!: HTMLInputElement;
    private benchmarkScenario3s2!: HTMLInputElement;
    private benchmarkScenario5s1!: HTMLInputElement;
    private benchmarkScenario5s2!: HTMLInputElement;
    private startBenchmarkBtn!: HTMLButtonElement;
    private benchmarkProgress!: HTMLElement;
    private benchmarkChart!: HTMLCanvasElement;
    private chartInstance: Chart | null = null;

    constructor(callbacks: UICallbacks) {
        this.getElements();
        this.addEventListeners(callbacks);
    }

    private getElements(): void {
        this.testBtn = document.getElementById('testBtn') as HTMLButtonElement;
        this.trainBtn = document.getElementById('trainBtn') as HTMLButtonElement;
        this.nextStepBtn = document.getElementById('nextStepBtn') as HTMLButtonElement;
        this.applyChangesBtn = document.getElementById('applyChangesBtn') as HTMLButtonElement;
        this.trainingInfo = document.getElementById('trainingInfo') as HTMLElement;
        this.accuracySpan = document.getElementById('accuracySpan') as HTMLElement;
        this.generationsSpan = document.getElementById('generationsSpan') as HTMLElement;
        this.computationTimeSpan = document.getElementById('computationTimeSpan') as HTMLElement;
        this.decreaseLayersBtn = document.getElementById('decreaseLayersBtn') as HTMLButtonElement;
        this.increaseLayersBtn = document.getElementById('increaseLayersBtn') as HTMLButtonElement;
        this.hiddenLayerCountSpan = document.getElementById('hiddenLayerCount') as HTMLElement;
        this.decreaseResBtn = document.getElementById('decreaseResBtn') as HTMLButtonElement;
        this.increaseResBtn = document.getElementById('increaseResBtn') as HTMLButtonElement;
        this.resolutionSpan = document.getElementById('resolutionSpan') as HTMLElement;
        this.decreaseLetterBtn = document.getElementById('decreaseLetterBtn') as HTMLButtonElement;
        this.increaseLetterBtn = document.getElementById('increaseLetterBtn') as HTMLButtonElement;
        this.maxLetterSpan = document.getElementById('maxLetterSpan') as HTMLElement;
        this.decreaseRotationBtn = document.getElementById('decreaseRotationBtn') as HTMLButtonElement;
        this.increaseRotationBtn = document.getElementById('increaseRotationBtn') as HTMLButtonElement;
        this.rotationSpan = document.getElementById('rotationSpan') as HTMLElement;
        this.decreaseNeighborBtn = document.getElementById('decreaseNeighborBtn') as HTMLButtonElement;
        this.increaseNeighborBtn = document.getElementById('increaseNeighborBtn') as HTMLButtonElement;
        this.neighborDistanceSpan = document.getElementById('neighborDistanceSpan') as HTMLElement;
        this.fillRandomBtn = document.getElementById('fillRandomBtn') as HTMLButtonElement;
        this.fillZeroBtn = document.getElementById('fillZeroBtn') as HTMLButtonElement;
        this.pruneBtn = document.getElementById('pruneBtn') as HTMLButtonElement;
        this.algoBackpropagationBtn = document.getElementById('algoBackpropagationBtn') as HTMLButtonElement;
        this.algoConvolutionalBtn = document.getElementById('algoConvolutionalBtn') as HTMLButtonElement;
        this.algoDarwinBtn = document.getElementById('algoDarwinBtn') as HTMLButtonElement;
        this.convolutionalParams = document.getElementById('convolutionalParams') as HTMLElement;
        this.darwinParams = document.getElementById('darwinParams') as HTMLElement;
        // Conv L1
        this.decreaseFiltersBtn = document.getElementById('decreaseFiltersBtn') as HTMLButtonElement;
        this.increaseFiltersBtn = document.getElementById('increaseFiltersBtn') as HTMLButtonElement;
        this.filterCountSpan = document.getElementById('filterCountSpan') as HTMLElement;
        this.decreaseFilterSizeBtn = document.getElementById('decreaseFilterSizeBtn') as HTMLButtonElement;
        this.increaseFilterSizeBtn = document.getElementById('increaseFilterSizeBtn') as HTMLButtonElement;
        this.filterSizeSpan = document.getElementById('filterSizeSpan') as HTMLElement;
        this.decreaseStrideBtn = document.getElementById('decreaseStrideBtn') as HTMLButtonElement;
        this.increaseStrideBtn = document.getElementById('increaseStrideBtn') as HTMLButtonElement;
        this.strideSpan = document.getElementById('strideSpan') as HTMLElement;
        // Conv L2
        this.convLayer2Params = document.getElementById('convLayer2Params') as HTMLElement;
        this.decreaseFiltersBtn2 = document.getElementById('decreaseFiltersBtn2') as HTMLButtonElement;
        this.increaseFiltersBtn2 = document.getElementById('increaseFiltersBtn2') as HTMLButtonElement;
        this.filterCountSpan2 = document.getElementById('filterCountSpan2') as HTMLElement;
        this.decreaseFilterSizeBtn2 = document.getElementById('decreaseFilterSizeBtn2') as HTMLButtonElement;
        this.increaseFilterSizeBtn2 = document.getElementById('increaseFilterSizeBtn2') as HTMLButtonElement;
        this.filterSizeSpan2 = document.getElementById('filterSizeSpan2') as HTMLElement;
        this.decreaseStrideBtn2 = document.getElementById('decreaseStrideBtn2') as HTMLButtonElement;
        this.increaseStrideBtn2 = document.getElementById('increaseStrideBtn2') as HTMLButtonElement;
        this.strideSpan2 = document.getElementById('strideSpan2') as HTMLElement;
        // Darwin
        this.topologySharedBtn = document.getElementById('topologySharedBtn') as HTMLButtonElement;
        this.topologyIndependentBtn = document.getElementById('topologyIndependentBtn') as HTMLButtonElement;
        this.darwinTrainingSelectorGroup = document.getElementById('darwin-training-selector-group') as HTMLElement;
        this.trainingOverallBtn = document.getElementById('trainingOverallBtn') as HTMLButtonElement;
        this.trainingIndividualBtn = document.getElementById('trainingIndividualBtn') as HTMLButtonElement;
        this.decreaseEliteBtn = document.getElementById('decreaseEliteBtn') as HTMLButtonElement;
        this.increaseEliteBtn = document.getElementById('increaseEliteBtn') as HTMLButtonElement;
        this.eliteSpan = document.getElementById('eliteSpan') as HTMLElement;
        this.densitySlider = document.getElementById('densitySlider') as HTMLInputElement;
        this.densitySpan = document.getElementById('densitySpan') as HTMLElement;
        this.devAidBtn = document.getElementById('devAidBtn') as HTMLButtonElement;
        this.minMutationRateInput = document.getElementById('minMutationRateInput') as HTMLInputElement;
        this.maxMutationRateInput = document.getElementById('maxMutationRateInput') as HTMLInputElement;
        this.modeAutoBtn = document.getElementById('modeAutoBtn') as HTMLButtonElement;
        this.modeStepBtn = document.getElementById('modeStepBtn') as HTMLButtonElement;
        this.autoExpandBtn = document.getElementById('autoExpandBtn') as HTMLButtonElement;
        this.benchmarkBtn = document.getElementById('benchmarkBtn') as HTMLButtonElement;
        this.showAllConnectionsBtn = document.getElementById('showAllConnectionsBtn') as HTMLButtonElement;
        this.benchmarkModal = document.getElementById('benchmarkModal') as HTMLElement;
        this.benchmarkCloseBtn = document.getElementById('benchmarkCloseBtn') as HTMLElement;
        this.filterCountStartInput = document.getElementById('filterCountStart') as HTMLInputElement;
        this.filterCountEndInput = document.getElementById('filterCountEnd') as HTMLInputElement;
        this.runsPerSettingInput = document.getElementById('runsPerSetting') as HTMLInputElement;
        this.benchmarkScenario3s1 = document.getElementById('benchmarkScenario3s1') as HTMLInputElement;
        this.benchmarkScenario3s2 = document.getElementById('benchmarkScenario3s2') as HTMLInputElement;
        this.benchmarkScenario5s1 = document.getElementById('benchmarkScenario5s1') as HTMLInputElement;
        this.benchmarkScenario5s2 = document.getElementById('benchmarkScenario5s2') as HTMLInputElement;
        this.startBenchmarkBtn = document.getElementById('startBenchmarkBtn') as HTMLButtonElement;
        this.benchmarkProgress = document.getElementById('benchmarkProgress') as HTMLElement;
        this.benchmarkChart = document.getElementById('benchmarkChart') as HTMLCanvasElement;
    }
    
    private addEventListeners(callbacks: UICallbacks): void {
        this.testBtn.addEventListener('click', callbacks.onTestClick);
        this.trainBtn.addEventListener('click', callbacks.onTrainClick);
        this.nextStepBtn.addEventListener('click', callbacks.onNextStep);
        this.applyChangesBtn.addEventListener('click', callbacks.onApplyChanges);
        this.decreaseLayersBtn.addEventListener('click', callbacks.onDecreaseLayers);
        this.increaseLayersBtn.addEventListener('click', callbacks.onIncreaseLayers);
        this.decreaseResBtn.addEventListener('click', callbacks.onDecreaseRes);
        this.increaseResBtn.addEventListener('click', callbacks.onIncreaseRes);
        this.decreaseLetterBtn.addEventListener('click', callbacks.onDecreaseLetter);
        this.increaseLetterBtn.addEventListener('click', callbacks.onIncreaseLetter);
        this.decreaseRotationBtn.addEventListener('click', callbacks.onDecreaseRotation);
        this.increaseRotationBtn.addEventListener('click', callbacks.onIncreaseRotation);
        this.decreaseNeighborBtn.addEventListener('click', callbacks.onDecreaseNeighbor);
        this.increaseNeighborBtn.addEventListener('click', callbacks.onIncreaseNeighbor);
        this.fillRandomBtn.addEventListener('click', () => callbacks.onFillChange('random'));
        this.fillZeroBtn.addEventListener('click', () => callbacks.onFillChange('zero'));
        this.pruneBtn.addEventListener('click', callbacks.onPruneToggle);
        this.algoBackpropagationBtn.addEventListener('click', () => callbacks.onAlgoChange('backpropagation'));
        this.algoConvolutionalBtn.addEventListener('click', () => callbacks.onAlgoChange('convolutional'));
        this.algoDarwinBtn.addEventListener('click', () => callbacks.onAlgoChange('darwin'));
        // Conv L1
        this.decreaseFiltersBtn.addEventListener('click', callbacks.onDecreaseFilters);
        this.increaseFiltersBtn.addEventListener('click', callbacks.onIncreaseFilters);
        this.decreaseFilterSizeBtn.addEventListener('click', callbacks.onDecreaseFilterSize);
        this.increaseFilterSizeBtn.addEventListener('click', callbacks.onIncreaseFilterSize);
        this.decreaseStrideBtn.addEventListener('click', callbacks.onDecreaseStride);
        this.increaseStrideBtn.addEventListener('click', callbacks.onIncreaseStride);
        // Conv L2
        this.decreaseFiltersBtn2.addEventListener('click', callbacks.onDecreaseFilters2);
        this.increaseFiltersBtn2.addEventListener('click', callbacks.onIncreaseFilters2);
        this.decreaseFilterSizeBtn2.addEventListener('click', callbacks.onDecreaseFilterSize2);
        this.increaseFilterSizeBtn2.addEventListener('click', callbacks.onIncreaseFilterSize2);
        this.decreaseStrideBtn2.addEventListener('click', callbacks.onDecreaseStride2);
        this.increaseStrideBtn2.addEventListener('click', callbacks.onIncreaseStride2);
        // Darwin
        this.topologySharedBtn.addEventListener('click', () => callbacks.onTopologyChange('shared'));
        this.topologyIndependentBtn.addEventListener('click', () => callbacks.onTopologyChange('independent'));
        this.trainingOverallBtn.addEventListener('click', () => callbacks.onDarwinTrainingModeChange('overall'));
        this.trainingIndividualBtn.addEventListener('click', () => callbacks.onDarwinTrainingModeChange('individual'));
        this.decreaseEliteBtn.addEventListener('click', callbacks.onDecreaseElite);
        this.increaseEliteBtn.addEventListener('click', callbacks.onIncreaseElite);
        this.densitySlider.addEventListener('input', () => callbacks.onDensityChange(parseInt(this.densitySlider.value, 10)));
        this.devAidBtn.addEventListener('click', callbacks.onDevAidToggle);
        this.minMutationRateInput.addEventListener('change', () => callbacks.onMinMutationRateChange(parseFloat(this.minMutationRateInput.value)));
        this.maxMutationRateInput.addEventListener('change', () => callbacks.onMaxMutationRateChange(parseFloat(this.maxMutationRateInput.value)));
        this.modeAutoBtn.addEventListener('click', () => callbacks.onStepModeChange('auto'));
        this.modeStepBtn.addEventListener('click', () => callbacks.onStepModeChange('step'));
        this.autoExpandBtn.addEventListener('click', callbacks.onAutoExpandToggle);
        this.showAllConnectionsBtn.addEventListener('click', callbacks.onShowAllConnectionsToggle);
        this.benchmarkBtn.addEventListener('click', callbacks.onBenchmarkClick);

        this.benchmarkCloseBtn.addEventListener('click', () => this.showBenchmarkModal(false));
        this.startBenchmarkBtn.addEventListener('click', () => {
            callbacks.onStartBenchmark({
                filterCountStart: parseInt(this.filterCountStartInput.value, 10),
                filterCountEnd: parseInt(this.filterCountEndInput.value, 10),
                runs: parseInt(this.runsPerSettingInput.value, 10),
                scenarios: {
                    s31: this.benchmarkScenario3s1.checked,
                    s32: this.benchmarkScenario3s2.checked,
                    s51: this.benchmarkScenario5s1.checked,
                    s52: this.benchmarkScenario5s2.checked
                }
            });
        });

        window.addEventListener('pointerdown', callbacks.onFirstInteraction);
        window.addEventListener('keydown', callbacks.onFirstInteraction);
    }

    public updateSpans(state: AppState) {
        this.hiddenLayerCountSpan.innerText = state.hiddenLayerCount.toString();
        this.resolutionSpan.innerText = `${state.resolution}x${state.resolution}`;
        this.maxLetterSpan.innerText = state.maxLetter;
        this.rotationSpan.innerText = `±${state.letterRotationAngle}°`;
        this.neighborDistanceSpan.innerText = state.neighborDistance.toString();
        // Conv L1
        this.filterCountSpan.innerText = state.filterCount.toString();
        const filterDim = state.filterSize * 2 + 1;
        this.filterSizeSpan.innerText = `${filterDim}x${filterDim}`;
        this.strideSpan.innerText = state.stride.toString();
        // Conv L2
        this.filterCountSpan2.innerText = state.filterCount2.toString();
        const filterDim2 = state.filterSize2 * 2 + 1;
        this.filterSizeSpan2.innerText = `${filterDim2}x${filterDim2}`;
        this.strideSpan2.innerText = state.stride2.toString();
        // Darwin
        this.eliteSpan.innerText = state.eliteSize.toString();
        this.densitySpan.innerText = `${state.initialConnectionDensity}%`;
        this.densitySlider.value = state.initialConnectionDensity.toString();
        this.minMutationRateInput.value = state.minMutationRate.toString();
        this.maxMutationRateInput.value = state.maxMutationRate.toString();
        this.generationsSpan.innerText = state.totalGenerations.toString();
        this.computationTimeSpan.innerText = `${state.computationTime.toFixed(1)}s`;
    }

    public updateToggleButtons(state: AppState) {
        this.algoBackpropagationBtn.classList.toggle('active', state.nnType === 'backpropagation');
        this.algoConvolutionalBtn.classList.toggle('active', state.nnType === 'convolutional');
        this.algoDarwinBtn.classList.toggle('active', state.nnType === 'darwin');
        
        this.convolutionalParams.style.display = state.nnType === 'convolutional' ? 'flex' : 'none';
        this.darwinParams.style.display = state.nnType === 'darwin' ? 'flex' : 'none';
        
        // Handle Conv Layer 2 visibility
        this.convLayer2Params.style.display = (state.nnType === 'convolutional' && state.hiddenLayerCount >= 2) ? 'flex' : 'none';

        const modeSelectorGroup = document.getElementById('mode-selector')?.parentElement;
        if (modeSelectorGroup) {
            modeSelectorGroup.style.display = state.nnType === 'darwin' ? 'flex' : 'none';
        }

        this.benchmarkBtn.style.display = state.nnType === 'convolutional' ? 'inline-block' : 'none';

        const isIndependent = state.darwinTopology === 'independent';
        this.topologySharedBtn.classList.toggle('active', !isIndependent);
        this.topologyIndependentBtn.classList.toggle('active', isIndependent);
        this.darwinTrainingSelectorGroup.style.display = (state.nnType === 'darwin' && isIndependent) ? 'flex' : 'none';

        this.trainingOverallBtn.classList.toggle('active', state.darwinTrainingMode === 'overall');
        this.trainingIndividualBtn.classList.toggle('active', state.darwinTrainingMode === 'individual');

        this.fillRandomBtn.classList.toggle('active', state.neuronFillType === 'random');
        this.fillZeroBtn.classList.toggle('active', state.neuronFillType === 'zero');

        this.pruneBtn.innerText = state.pruneZeroWeightNeurons ? 'AN' : 'AUS';
        this.pruneBtn.classList.toggle('active', state.pruneZeroWeightNeurons);

        this.devAidBtn.innerText = state.useDevelopmentAid ? 'AN' : 'AUS';
        this.devAidBtn.classList.toggle('active', state.useDevelopmentAid);

        this.modeAutoBtn.classList.toggle('active', state.stepMode === 'auto');
        this.modeStepBtn.classList.toggle('active', state.stepMode === 'step');

        this.autoExpandBtn.innerText = state.autoExpandEnabled ? 'AN' : 'AUS';
        this.autoExpandBtn.classList.toggle('active', state.autoExpandEnabled);

        this.showAllConnectionsBtn.innerText = state.showAllConnections ? 'AN' : 'AUS';
        this.showAllConnectionsBtn.classList.toggle('active', state.showAllConnections);
    }
    
    public setControlsEnabled(state: AppState, enabled: boolean): void {
        this.testBtn.disabled = !enabled;
        this.applyChangesBtn.disabled = !enabled;
        this.benchmarkBtn.disabled = !enabled;
        
        this.increaseLayersBtn.disabled = !enabled || state.hiddenLayerCount >= 5;
        this.decreaseLayersBtn.disabled = !enabled || state.hiddenLayerCount <= 0;
        
        const resIndex = state.possibleResolutions.indexOf(state.resolution);
        this.increaseResBtn.disabled = !enabled || resIndex >= state.possibleResolutions.length - 1;
        this.decreaseResBtn.disabled = !enabled || resIndex <= 0;

        const letterIndex = state.alphabet.indexOf(state.maxLetter);
        this.increaseLetterBtn.disabled = !enabled || letterIndex >= state.alphabet.length - 1;
        this.decreaseLetterBtn.disabled = !enabled || letterIndex <= 0;
        
        this.increaseRotationBtn.disabled = !enabled || state.letterRotationAngle >= 45;
        this.decreaseRotationBtn.disabled = !enabled || state.letterRotationAngle <= 0;

        this.increaseNeighborBtn.disabled = !enabled || state.neighborDistance >= 8;
        this.decreaseNeighborBtn.disabled = !enabled || state.neighborDistance <= 1;

        this.fillRandomBtn.disabled = !enabled;
        this.fillZeroBtn.disabled = !enabled;
        this.pruneBtn.disabled = !enabled;

        // Conv L1
        this.increaseFiltersBtn.disabled = !enabled || state.filterCount >= 32;
        this.decreaseFiltersBtn.disabled = !enabled || state.filterCount <= 1;
        this.increaseFilterSizeBtn.disabled = !enabled || state.filterSize >= 3;
        this.decreaseFilterSizeBtn.disabled = !enabled || state.filterSize <= 0;
        this.increaseStrideBtn.disabled = !enabled || state.stride >= 4;
        this.decreaseStrideBtn.disabled = !enabled || state.stride <= 1;

        // Conv L2
        this.increaseFiltersBtn2.disabled = !enabled || state.filterCount2 >= 32;
        this.decreaseFiltersBtn2.disabled = !enabled || state.filterCount2 <= 1;
        this.increaseFilterSizeBtn2.disabled = !enabled || state.filterSize2 >= 3;
        this.decreaseFilterSizeBtn2.disabled = !enabled || state.filterSize2 <= 0;
        this.increaseStrideBtn2.disabled = !enabled || state.stride2 >= 4;
        this.decreaseStrideBtn2.disabled = !enabled || state.stride2 <= 1;

        // Darwin
        this.topologySharedBtn.disabled = !enabled;
        this.topologyIndependentBtn.disabled = !enabled;
        this.trainingOverallBtn.disabled = !enabled;
        this.trainingIndividualBtn.disabled = !enabled;
        this.increaseEliteBtn.disabled = !enabled || state.eliteSize >= 50;
        this.decreaseEliteBtn.disabled = !enabled || state.eliteSize <= 1;
        this.densitySlider.disabled = !enabled;
        this.devAidBtn.disabled = !enabled;
        this.minMutationRateInput.disabled = !enabled;
        this.maxMutationRateInput.disabled = !enabled;
        this.modeAutoBtn.disabled = !enabled;
        this.autoExpandBtn.disabled = !enabled;
        this.showAllConnectionsBtn.disabled = !enabled;

        const isStepModeAvailable = state.nnType === 'darwin' && 
                                    (state.darwinTopology === 'shared' || 
                                     (state.darwinTopology === 'independent' && state.darwinTrainingMode === 'individual'));
        this.modeStepBtn.disabled = !enabled || !isStepModeAvailable;
    }
    
    public updateTrainingInfo(text: string) {
        this.trainingInfo.innerText = text;
    }
    public updateAccuracy(val: number) {
        this.accuracySpan.innerText = `${val.toFixed(1)}%`;
    }
    
    public showInitialHint() {
        this.trainBtn.classList.add('hint-glow');
    }
    public hideInitialHint() {
        this.trainBtn.classList.remove('hint-glow');
    }

    public setTrainingButtonState(state: 'idle' | 'training' | 'stopping') {
        if (state === 'idle') {
            this.trainBtn.innerHTML = "🏋️";
            this.trainBtn.title = "Netzwerk trainieren";
            this.trainBtn.classList.remove('stop-button');
            this.trainBtn.disabled = false;
        } else if (state === 'training') {
            this.trainBtn.innerHTML = "⏹️";
            this.trainBtn.title = "Training stoppen";
            this.trainBtn.classList.add('stop-button');
            this.trainBtn.disabled = false;
        } else if (state === 'stopping') {
            this.trainBtn.disabled = true;
            this.trainingInfo.innerText = "Training wird gestoppt...";
        }
    }

    public showNextStepButton(show: boolean) {
        this.nextStepBtn.style.display = show ? 'inline-block' : 'none';
    }

    public resetUIafterTraining(message: string, onComplete: () => void) {
        this.updateTrainingInfo(message);
        onComplete();
        this.setTrainingButtonState('idle');
        this.showNextStepButton(false);
    }

    // Benchmark Modal Methods
    public showBenchmarkModal(show: boolean): void {
        this.benchmarkModal.style.display = show ? 'flex' : 'none';
    }

    public setBenchmarkControlsEnabled(enabled: boolean): void {
        this.startBenchmarkBtn.disabled = !enabled;
        this.filterCountStartInput.disabled = !enabled;
        this.filterCountEndInput.disabled = !enabled;
        this.runsPerSettingInput.disabled = !enabled;
        this.benchmarkScenario3s1.disabled = !enabled;
        this.benchmarkScenario3s2.disabled = !enabled;
        this.benchmarkScenario5s1.disabled = !enabled;
        this.benchmarkScenario5s2.disabled = !enabled;
    }

    public updateBenchmarkProgress(text: string): void {
        this.benchmarkProgress.innerText = text;
    }

    public renderBenchmarkChart(data: { datasets: any[] }): void {
        if (this.chartInstance) {
            this.chartInstance.destroy();
        }
        const ctx = this.benchmarkChart.getContext('2d');
        if (!ctx) return;

        this.chartInstance = new Chart(ctx, {
            type: 'scatter', // Base type to allow linear x-axis
            data: {
                datasets: data.datasets,
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: {
                        type: 'linear',
                        position: 'bottom',
                        title: { display: true, text: 'Filteranzahl', color: '#e0e0e0' },
                        ticks: { color: '#e0e0e0' },
                        grid: { color: 'rgba(224, 224, 224, 0.1)' }
                    },
                    y: {
                        title: { display: true, text: 'Zeit (s)', color: '#e0e0e0' },
                        beginAtZero: true,
                        ticks: { color: '#e0e0e0' },
                        grid: { color: 'rgba(224, 224, 224, 0.2)' }
                    }
                },
                plugins: {
                    legend: {
                        labels: {
                            color: '#e0e0e0'
                        }
                    },
                    tooltip: {
                        callbacks: {
                            label: function(context) {
                                let label = context.dataset.label || '';
                                if (label) {
                                    label += ': ';
                                }
                                if (context.parsed.y !== null) {
                                    label += `${context.parsed.y.toFixed(3)}s`;
                                }
                                return label;
                            }
                        }
                    }
                }
            }
        });
    }
}
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { NN_Backpropagation } from './_nn.js';
import { NN_Convolutional } from './_nn_convolutional.js';
import { NN_darwin_shared } from './_nn_darwin_shared.js';
import { NN_darwin as NN_darwin_independent } from './_nn_darwin.js';

export class Visualizer {
    private renderer!: THREE.WebGLRenderer;
    private scene!: THREE.Scene;
    private camera!: THREE.PerspectiveCamera;
    private controls!: OrbitControls;
    private directionalLight!: THREE.DirectionalLight;

    private isCameraInteracting: boolean = false;
    private onFirstInteraction: () => void;

    // 3D Object References
    private neuronMeshes: THREE.Mesh[][] = [];
    private connectionLines: THREE.Line[] = [];
    private inputCubes: THREE.Mesh[] = [];
    private outputLabels: THREE.Sprite[] = [];
    private neuronIdToMeshMap: Map<string | number, THREE.Mesh> = new Map();
    private filterKernelCubes: THREE.Mesh[][][] = []; // Now 3D for multiple conv layers

    constructor(canvasContainer: HTMLElement, onFirstInteraction: () => void) {
        this.onFirstInteraction = onFirstInteraction;
        this.init3D(canvasContainer);
        window.addEventListener('resize', () => this.onWindowResize(canvasContainer));
    }

    public init3D(canvasContainer: HTMLElement): void {
        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(75, canvasContainer.clientWidth / canvasContainer.clientHeight, 0.1, 1000);
        this.camera.position.set(-166.603, 19.216, -139.190);

        const canvas = document.getElementById('nnCanvas') as HTMLCanvasElement;
        this.renderer = new THREE.WebGLRenderer({ canvas: canvas, antialias: true, alpha: true });
        this.renderer.setSize(canvasContainer.clientWidth, canvasContainer.clientHeight);
        
        this.controls = new OrbitControls(this.camera, this.renderer.domElement);
        this.controls.target.set(-24.385, 11.386, -7.691);
        this.controls.enableDamping = false;

        this.controls.addEventListener('start', () => {
            this.isCameraInteracting = true;
            this.onFirstInteraction();
        });
        this.controls.addEventListener('end', () => {
            this.isCameraInteracting = false;
        });
        
        const ambientLight = new THREE.AmbientLight(0x404040, 2);
        this.scene.add(ambientLight);
        this.directionalLight = new THREE.DirectionalLight(0xffffff, 1.5);
        this.directionalLight.position.copy(this.camera.position);
        this.scene.add(this.directionalLight);
    }

    public getIsCameraInteracting(): boolean {
        return this.isCameraInteracting;
    }

    public clearScene(): void {
        this.neuronMeshes.flat().forEach(mesh => {
            if (mesh.geometry) mesh.geometry.dispose();
            if (mesh.material) (mesh.material as THREE.Material).dispose();
            this.scene.remove(mesh);
        });
        this.neuronIdToMeshMap.forEach(mesh => {
            if (mesh.geometry) mesh.geometry.dispose();
            if (mesh.material) (mesh.material as THREE.Material).dispose();
            this.scene.remove(mesh);
        });
        this.connectionLines.forEach(line => {
            if (line.geometry) line.geometry.dispose();
            if (line.material) (line.material as THREE.Material).dispose();
            this.scene.remove(line);
        });
        this.inputCubes.forEach(cube => {
            if (cube.geometry) cube.geometry.dispose();
            if (cube.material) (cube.material as THREE.Material).dispose();
            this.scene.remove(cube);
        });
        this.outputLabels.forEach(label => {
            if (label.material.map) label.material.map.dispose();
            label.material.dispose();
            this.scene.remove(label);
        });
         this.filterKernelCubes.flat(2).forEach(cube => {
            if (cube.geometry) cube.geometry.dispose();
            if (cube.material) (cube.material as THREE.Material).dispose();
            this.scene.remove(cube);
        });

        this.neuronMeshes = [];
        this.connectionLines = [];
        this.inputCubes = [];
        this.outputLabels = [];
        this.neuronIdToMeshMap.clear();
        this.filterKernelCubes = [];
    }

    public buildVisuals(network: any, nnType: string, darwinTopology: string, letterData: any, resolution: number, showAllConnections: boolean): void {
        if (nnType === 'darwin') {
            if (darwinTopology === 'shared') {
                const networkToBuild = (network as NN_darwin_shared).bestNetwork.network;
                this.buildSharedDarwin3DVisuals(networkToBuild, letterData, resolution);
            } else { // independent
                const individualToBuild = (network as NN_darwin_independent).bestNetwork;
                this.buildIndependentDarwin3DVisuals(individualToBuild, letterData, resolution);
            }
        } else if (network instanceof NN_Convolutional) {
             this.buildConvolutional3DVisuals(network, letterData, showAllConnections);
        } else if (network instanceof NN_Backpropagation) {
            this.buildBackpropagation3DVisuals(network, letterData, resolution, showAllConnections);
        }
    }

    private buildBackpropagation3DVisuals(network: NN_Backpropagation, letterData: any, resolution: number, showAllConnections: boolean): void {
        const layerSizes = network.layerSizes;
        const LAYER_GAP_X = 60;
        const neuronPositions: THREE.Vector3[][] = [];

        const neuronGeom = new THREE.SphereGeometry(2, 16, 16);
        const cubeGeom = new THREE.BoxGeometry(3, 3, 3);

        for (let i = 0; i < layerSizes.length; i++) {
            const layerSize = layerSizes[i];
            const layerNeuronMeshes: THREE.Mesh[] = [];
            const layerNeuronPositions: THREE.Vector3[] = [];
            const xPos = (-layerSizes.length / 2 + i) * LAYER_GAP_X;
            const isOutputLayer = (i === layerSizes.length - 1);

            if (i === 0) { // Input Layer Grid
                const gridSize = resolution;
                const spacing = 5;
                for (let row = 0; row < gridSize; row++) {
                    for (let col = 0; col < gridSize; col++) {
                        const z = (col - (gridSize - 1) / 2) * spacing;
                        const y = ((gridSize - 1) / 2 - row) * spacing;
                        const pos = new THREE.Vector3(xPos, y, z);
                        layerNeuronPositions.push(pos);

                        const cubeMat = new THREE.MeshStandardMaterial({ color: 0xbb86fc, emissive: 0x000000, roughness: 0.5 });
                        const cube = new THREE.Mesh(cubeGeom, cubeMat);
                        cube.position.copy(pos);
                        this.scene.add(cube);
                        this.inputCubes.push(cube);
                    }
                }
            } else { // Hidden and Output Layers
                const checkerboardMap = (network as any).checkerboardMap;
                if (i === 1 && checkerboardMap) { // Specific to Backpropagation's sparse layer
                    const inputGridSize = resolution;
                    const spacing = 5;
                    for (let j = 0; j < layerSize; j++) {
                        const originalIndex = checkerboardMap[j];
                        const col = originalIndex % inputGridSize;
                        const row = Math.floor(originalIndex / inputGridSize);
                        
                        const z = (col - (inputGridSize - 1) / 2) * spacing;
                        const y = ((inputGridSize - 1) / 2 - row) * spacing;
                        const pos = new THREE.Vector3(xPos, y, z);
                        layerNeuronPositions.push(pos);
                        
                        const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                        const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                        neuronMesh.position.copy(pos);
                        this.scene.add(neuronMesh);
                        layerNeuronMeshes.push(neuronMesh);
                    }
                } else { // General case for all other layers
                    const dims = this.getGridDimensions(layerSize);
                    const gridCols = dims.cols;
                    const gridRows = dims.rows;
                    const spacing = isOutputLayer ? 12 : 8;
                    
                    for (let row = 0; row < gridRows; row++) {
                        for (let col = 0; col < gridCols; col++) {
                            const neuronIndex = row * gridCols + col;
                            if (neuronIndex >= layerSize) continue;
                            const z = (col - (gridCols - 1) / 2) * spacing;
                            const y = ((gridRows - 1) / 2 - row) * spacing;
                            const pos = new THREE.Vector3(xPos, y, z);
                            layerNeuronPositions.push(pos);
                            
                            const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                            const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                            neuronMesh.position.copy(pos);
                            this.scene.add(neuronMesh);
                            layerNeuronMeshes.push(neuronMesh);

                            if (isOutputLayer) {
                                const letter = letterData.labels[neuronIndex];
                                if (letter) {
                                    const textSprite = this.createTextSprite(letter);
                                    textSprite.position.set(pos.x, pos.y, pos.z - 4);
                                    this.scene.add(textSprite);
                                    this.outputLabels.push(textSprite);
                                }
                            }
                        }
                    }
                }
                this.neuronMeshes.push(layerNeuronMeshes);
            }
            neuronPositions.push(layerNeuronPositions);
        }

        for (let i = 0; i < network.layers.length; i++) {
            const layer = network.layers[i] as any[];
            const prevPositions = neuronPositions[i];
            const currentPositions = neuronPositions[i+1];
            
            for (let j = 0; j < layer.length; j++) {
                if (!showAllConnections && j > 0) {
                    continue;
                }
                const neuron = layer[j];
                const endPoint = currentPositions[j];
                const inputIndices = neuron.inputIndices || Array.from(Array(neuron.weights.length).keys());

                for (let k = 0; k < inputIndices.length; k++) {
                    const startPoint = prevPositions[inputIndices[k]];
                    if (startPoint && endPoint) {
                        const points = [startPoint, endPoint];
                        const lineGeom = new THREE.BufferGeometry().setFromPoints(points);
                        const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.2 });
                        const line = new THREE.Line(lineGeom, lineMat);
                        this.scene.add(line);
                        this.connectionLines.push(line);
                    }
                }
            }
        }
    }

    private buildConvolutional3DVisuals(network: NN_Convolutional, letterData: any, showAllConnections: boolean): void {
        const totalLayers = network.convLayersConfig.length + network.denseLayerSizes.length;
        const LAYER_GAP_X = 80;
        const neuronPositions: THREE.Vector3[][] = [];
        
        const neuronGeom = new THREE.SphereGeometry(1.5, 12, 12);
        const cubeGeom = new THREE.BoxGeometry(3, 3, 3);
        const kernelCubeGeom = new THREE.BoxGeometry(2.5, 2.5, 2.5);
        
        // --- Layer 0: Input Layer ---
        const inputLayerPositions: THREE.Vector3[] = [];
        const inputLayerX = (-totalLayers / 2) * LAYER_GAP_X;
        const inputSpacing = 5;
        const inputResolution = network.convLayersConfig.length > 0 ? network.convLayersConfig[0].inputResolution : Math.sqrt(network.denseLayerSizes[0]);
        for (let row = 0; row < inputResolution; row++) {
            for (let col = 0; col < inputResolution; col++) {
                const z = (col - (inputResolution - 1) / 2) * inputSpacing;
                const y = ((inputResolution - 1) / 2 - row) * inputSpacing;
                const pos = new THREE.Vector3(inputLayerX, y, z);
                inputLayerPositions.push(pos);
    
                const cubeMat = new THREE.MeshStandardMaterial({ color: 0xbb86fc, emissive: 0x000000, roughness: 0.5 });
                const cube = new THREE.Mesh(cubeGeom, cubeMat);
                cube.position.copy(pos);
                this.scene.add(cube);
                this.inputCubes.push(cube);
            }
        }
        neuronPositions.push(inputLayerPositions);
    
        // --- Convolutional Layers ---
        for (let i = 0; i < network.convLayersConfig.length; i++) {
            const config = network.convLayersConfig[i];
            const { filterCount, filterSize, stride, inputResolution } = config;
            const filterDim = filterSize * 2 + 1;
            const outDim = Math.floor((inputResolution - filterDim) / stride) + 1;
            
            const layerNeuronMeshes: THREE.Mesh[] = [];
            const layerPositions: THREE.Vector3[] = [];
            const layerX = (-totalLayers / 2 + (i + 1)) * LAYER_GAP_X;
            const layerFilterCubes: THREE.Mesh[][] = [];

            const featureMapNodeSpacing = 4;
            const kernelNodeSpacing = 3;
            const featureMapWidth = outDim > 1 ? (outDim - 1) * featureMapNodeSpacing : 0;
            const kernelWidth = filterDim > 1 ? (filterDim - 1) * kernelNodeSpacing : 0;
            const groupWidth = Math.max(featureMapWidth, kernelWidth);
        
            for (let f = 0; f < filterCount; f++) {
                const groupZCenter = (f - (filterCount - 1) / 2) * (groupWidth + 20);
                const featureMapHeight = outDim > 1 ? (outDim - 1) * featureMapNodeSpacing : 0;
                const kernelHeight = filterDim > 1 ? (filterDim - 1) * kernelNodeSpacing : 0;
                const yPadding = 15;
                const featureMapYOffset = -(yPadding / 2 + featureMapHeight / 2);
                const kernelYOffset = yPadding / 2 + kernelHeight / 2;
        
                // Feature Map
                for (let y = 0; y < outDim; y++) {
                    for (let x = 0; x < outDim; x++) {
                        const posZ = groupZCenter + (x - (outDim - 1) / 2) * featureMapNodeSpacing;
                        const posY = featureMapYOffset + ((outDim - 1) / 2 - y) * featureMapNodeSpacing;
                        const pos = new THREE.Vector3(layerX, posY, posZ);
                        layerPositions.push(pos);
        
                        const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                        const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                        neuronMesh.position.copy(pos);
                        this.scene.add(neuronMesh);
                        layerNeuronMeshes.push(neuronMesh);
                    }
                }
        
                // Filter Kernel
                const filterMeshes: THREE.Mesh[] = [];
                for (let fy = 0; fy < filterDim; fy++) {
                    for (let fx = 0; fx < filterDim; fx++) {
                        const weightIndex = fy * filterDim + fx;
                        const weight = network.filters[i][f].weights[weightIndex];
                        const posZ = groupZCenter + (fx - (filterDim - 1) / 2) * kernelNodeSpacing;
                        const posY = kernelYOffset + ((filterDim - 1) / 2 - fy) * kernelNodeSpacing;
                        const color = weight > 0 ? 0x03dac6 : 0xfc6289;
                        
                        const kernelMat = new THREE.MeshStandardMaterial({ color, roughness: 0.5 });
                        const kernelCube = new THREE.Mesh(kernelCubeGeom, kernelMat);
                        kernelCube.position.set(layerX, posY, posZ);
                        this.scene.add(kernelCube);
                        filterMeshes.push(kernelCube);
                    }
                }
                layerFilterCubes.push(filterMeshes);
            }
            this.neuronMeshes.push(layerNeuronMeshes);
            neuronPositions.push(layerPositions);
            this.filterKernelCubes.push(layerFilterCubes);
        }
    
        // --- Dense Layers ---
        for (let i = 1; i < network.denseLayerSizes.length; i++) {
            const layerSize = network.denseLayerSizes[i];
            const layerNeuronMeshes: THREE.Mesh[] = [];
            const layerPositions: THREE.Vector3[] = [];
            const xPos = (-totalLayers / 2 + network.convLayersConfig.length + i) * LAYER_GAP_X;
            const isOutputLayer = (i === network.denseLayerSizes.length - 1);
    
            const dims = this.getGridDimensions(layerSize);
            const gridCols = dims.cols;
            const gridRows = dims.rows;
            const spacing = isOutputLayer ? 12 : 8;
    
            for (let row = 0; row < gridRows; row++) {
                for (let col = 0; col < gridCols; col++) {
                    const neuronIndex = row * gridCols + col;
                    if (neuronIndex >= layerSize) continue;
                    const z = (col - (gridCols - 1) / 2) * spacing;
                    const y = ((gridRows - 1) / 2 - row) * spacing;
                    const pos = new THREE.Vector3(xPos, y, z);
                    layerPositions.push(pos);
    
                    const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                    const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                    neuronMesh.position.copy(pos);
                    this.scene.add(neuronMesh);
                    layerNeuronMeshes.push(neuronMesh);
    
                    if (isOutputLayer) {
                        const letter = letterData.labels[neuronIndex];
                        if (letter) {
                            const textSprite = this.createTextSprite(letter);
                            textSprite.position.set(pos.x, pos.y, pos.z - 4);
                            this.scene.add(textSprite);
                            this.outputLabels.push(textSprite);
                        }
                    }
                }
            }
            this.neuronMeshes.push(layerNeuronMeshes);
            neuronPositions.push(layerPositions);
        }
    
        // --- Connections ---
        for (let i = 0; i < network.layers.length; i++) {
            const layer = network.layers[i];
            const prevPositions = neuronPositions[i];
            const currentPositions = neuronPositions[i + 1];
    
            for (let j = 0; j < layer.length; j++) {
                const isConvLayer = layer[j].convLayerIndex !== undefined;
                if (!showAllConnections) {
                    if (isConvLayer) {
                        const config = network.convLayersConfig[layer[j].convLayerIndex];
                        const outDim = Math.floor((config.inputResolution - (config.filterSize*2+1)) / config.stride) + 1;
                        if ((j % (outDim * outDim)) !== 0) continue;
                    } else { // Dense layers
                        if (j > 0) continue;
                    }
                }
                
                const neuron = layer[j];
                const endPoint = currentPositions[j];
                const inputIndices = neuron.inputIndices || Array.from(Array(neuron.weights.length).keys());
    
                for (let k = 0; k < inputIndices.length; k++) {
                     if (!showAllConnections && isConvLayer && k >= (config.filterSize*2+1)**2) {
                        // For conv layers, only show connections for the first input map
                        break;
                    }
                    const startPoint = prevPositions[inputIndices[k]];
                    if (startPoint && endPoint) {
                        const points = [startPoint, endPoint];
                        const lineGeom = new THREE.BufferGeometry().setFromPoints(points);
                        const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.2 });
                        const line = new THREE.Line(lineGeom, lineMat);
                        this.scene.add(line);
                        this.connectionLines.push(line);
                    }
                }
            }
        }
    }

    private buildIndependentDarwin3DVisuals(individualToBuild: any, letterData: any, resolution: number): void {
        const subNetworks = individualToBuild.networks;
        if (!subNetworks || subNetworks.length === 0) return;
    
        const firstNet = subNetworks[0];
        const LAYER_GAP_X = 60;
        const neuronGeom = new THREE.SphereGeometry(2, 16, 16);
        const cubeGeom = new THREE.BoxGeometry(3, 3, 3);
        const neuronPositions = new Map<string | number, THREE.Vector3>();
        
        const totalLayersInSubnet = 2 + firstNet.potentialHiddenLayers;

        // Layer 0: Shared Inputs
        const inputGridSize = resolution;
        const inputSpacing = 5;
        for (let i = 0; i < firstNet.inputSize; i++) {
            const row = Math.floor(i / inputGridSize);
            const col = i % inputGridSize;
            const z = (col - (inputGridSize - 1) / 2) * inputSpacing;
            const y = ((inputGridSize - 1) / 2 - row) * inputSpacing;
            const xPos = (-totalLayersInSubnet / 2) * LAYER_GAP_X;
            const pos = new THREE.Vector3(xPos, y, z);
            neuronPositions.set(-(i + 1), pos);

            const cubeMat = new THREE.MeshStandardMaterial({ color: 0xbb86fc, emissive: 0x000000, roughness: 0.5 });
            const cube = new THREE.Mesh(cubeGeom, cubeMat);
            cube.position.copy(pos);
            this.scene.add(cube);
            this.inputCubes.push(cube);
        }

        // Per-Output Channels
        const CHANNEL_SPACING_Z = 80;
        
        subNetworks.forEach((net: any, netIndex: number) => {
            const zOffset = (netIndex - (subNetworks.length - 1) / 2) * CHANNEL_SPACING_Z;

            // Hidden and Output Layers for this sub-network
            const outputLayerIndex = 1 + net.potentialHiddenLayers;
            for (let layerIndex = 1; layerIndex < totalLayersInSubnet; layerIndex++) {
                const isOutputLayer = (layerIndex === outputLayerIndex);
                const xPos = (-totalLayersInSubnet / 2 + layerIndex) * LAYER_GAP_X;

                if (isOutputLayer) {
                    const neuronId = layerIndex * 1000 + 0;
                    const neuron = net.neurons.get(neuronId);
            
                    if (neuron) {
                        const pos = new THREE.Vector3(xPos, 0, zOffset); // Center it in its channel
                        const uniqueNeuronKey = `${netIndex}-${neuron.id}`;
                        neuronPositions.set(uniqueNeuronKey, pos);
            
                        const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                        const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                        neuronMesh.position.copy(pos);
                        this.scene.add(neuronMesh);
                        this.neuronIdToMeshMap.set(uniqueNeuronKey, neuronMesh);
            
                        const letter = letterData.labels[netIndex];
                        if (letter) {
                            const textSprite = this.createTextSprite(letter);
                            textSprite.position.set(pos.x, pos.y, pos.z - 4);
                            this.scene.add(textSprite);
                            this.outputLabels.push(textSprite);
                        }
                    }
                } else { // Hidden Layer
                    for (let slotIndex = 0; slotIndex < net.inputSize; slotIndex++) {
                        const neuronId = layerIndex * 1000 + slotIndex;
                        const neuron = net.neurons.get(neuronId);
            
                        if (neuron) {
                            const row = Math.floor(slotIndex / inputGridSize);
                            const col = slotIndex % inputGridSize;
                            const localZ = (col - (inputGridSize - 1) / 2) * inputSpacing;
                            const y = ((inputGridSize - 1) / 2 - row) * inputSpacing;
                            const pos = new THREE.Vector3(xPos, y, localZ + zOffset);
                            const uniqueNeuronKey = `${netIndex}-${neuron.id}`;
                            neuronPositions.set(uniqueNeuronKey, pos);
            
                            const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                            const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                            neuronMesh.position.copy(pos);
                            this.scene.add(neuronMesh);
                            this.neuronIdToMeshMap.set(uniqueNeuronKey, neuronMesh);
                        }
                    }
                }
            }

            // Connections for this sub-network
            for (const conn of net.connections.values()) {
                const fromIsInput = conn.from < 0;
                const startKey = fromIsInput ? conn.from : `${netIndex}-${conn.from}`;
                const endKey = `${netIndex}-${conn.to}`;

                const startPoint = neuronPositions.get(startKey);
                const endPoint = neuronPositions.get(endKey);

                if (startPoint && endPoint) {
                    const points = [startPoint, endPoint];
                    const lineGeom = new THREE.BufferGeometry().setFromPoints(points);
                    const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.2 });
                    const line = new THREE.Line(lineGeom, lineMat);
                    line.userData = { from: startKey, to: endKey, weight: conn.weight };
                    this.scene.add(line);
                    this.connectionLines.push(line);
                }
            }
        });
    }

    private buildSharedDarwin3DVisuals(networkToBuild: any, letterData: any, resolution: number): void {
        const { neurons, connections } = networkToBuild;
        if (!neurons || neurons.size === 0) return;
    
        const LAYER_GAP_X = 60;
        const neuronGeom = new THREE.SphereGeometry(2, 16, 16);
        const cubeGeom = new THREE.BoxGeometry(3, 3, 3);
        const neuronPositions = new Map<number, THREE.Vector3>();
    
        const layersMap = new Map<number, any[]>();
        neurons.forEach((neuron: any) => {
            if (!layersMap.has(neuron.layer)) layersMap.set(neuron.layer, []);
            layersMap.get(neuron.layer)!.push(neuron);
        });
    
        const sortedLayerNumbers = Array.from(layersMap.keys()).sort((a, b) => a - b);
        const totalLayers = sortedLayerNumbers.length + 1; // +1 for input layer
    
        const inputGridSize = resolution;
        const inputSpacing = 5;
        const inputXPos = (-totalLayers / 2) * LAYER_GAP_X;
        for (let i = 0; i < resolution * resolution; i++) {
            const row = Math.floor(i / inputGridSize);
            const col = i % inputGridSize;
            const z = (col - (inputGridSize - 1) / 2) * inputSpacing;
            const y = ((inputGridSize - 1) / 2 - row) * inputSpacing;
            const pos = new THREE.Vector3(inputXPos, y, z);
            neuronPositions.set(-(i + 1), pos);
    
            const cubeMat = new THREE.MeshStandardMaterial({ color: 0xbb86fc, emissive: 0x000000, roughness: 0.5 });
            const cube = new THREE.Mesh(cubeGeom, cubeMat);
            cube.position.copy(pos);
            this.scene.add(cube);
            this.inputCubes.push(cube);
        }
    
        sortedLayerNumbers.forEach((layerNum, index) => {
            const xPos = (-totalLayers / 2 + (index + 1)) * LAYER_GAP_X;
            const isOutputLayer = index === sortedLayerNumbers.length - 1;

            if (isOutputLayer) {
                const layerNeurons = layersMap.get(layerNum)!;
                const dims = this.getGridDimensions(layerNeurons.length);
                const gridCols = dims.cols;
                const gridRows = dims.rows;
                const spacing = 12;

                layerNeurons.forEach((neuron, neuronIndex) => {
                    const row = Math.floor(neuronIndex / gridCols);
                    const col = neuronIndex % gridCols;
                    const z = (col - (gridCols - 1) / 2) * spacing;
                    const y = ((gridRows - 1) / 2 - row) * spacing;
                    const pos = new THREE.Vector3(xPos, y, z);
                    neuronPositions.set(neuron.id, pos);
        
                    const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                    const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                    neuronMesh.position.copy(pos);
                    this.scene.add(neuronMesh);
                    this.neuronIdToMeshMap.set(neuron.id, neuronMesh);
        
                    const letter = letterData.labels[neuronIndex];
                    if (letter) {
                        const textSprite = this.createTextSprite(letter);
                        textSprite.position.set(pos.x, pos.y, pos.z - 4);
                        this.scene.add(textSprite);
                        this.outputLabels.push(textSprite);
                    }
                });
            } else { // Hidden Layers
                for (let slotIndex = 0; slotIndex < resolution * resolution; slotIndex++) {
                    const neuronId = layerNum * 1000 + slotIndex;
                    const neuron = neurons.get(neuronId);
                    if (neuron) {
                        const row = Math.floor(slotIndex / inputGridSize);
                        const col = slotIndex % inputGridSize;
                        const z = (col - (inputGridSize - 1) / 2) * inputSpacing;
                        const y = ((inputGridSize - 1) / 2 - row) * inputSpacing;
                        const pos = new THREE.Vector3(xPos, y, z);
                        neuronPositions.set(neuron.id, pos);
                        
                        const neuronMat = new THREE.MeshStandardMaterial({ color: 0xeeeeee, emissive: 0x000000, transparent: true, opacity: 0.8 });
                        const neuronMesh = new THREE.Mesh(neuronGeom, neuronMat);
                        neuronMesh.position.copy(pos);
                        this.scene.add(neuronMesh);
                        this.neuronIdToMeshMap.set(neuron.id, neuronMesh);
                    }
                }
            }
        });
    
        for (const conn of connections.values()) {
            const startPoint = neuronPositions.get(conn.from);
            const endPoint = neuronPositions.get(conn.to);
    
            if (startPoint && endPoint) {
                const points = [startPoint, endPoint];
                const lineGeom = new THREE.BufferGeometry().setFromPoints(points);
                const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.2 });
                const line = new THREE.Line(lineGeom, lineMat);
                line.userData = { from: conn.from, to: conn.to, weight: conn.weight };
                this.scene.add(line);
                this.connectionLines.push(line);
            }
        }
    }

    public updateVisuals(network: any, nnType: string, inputs: number[] | null = null, individualToUpdate?: any): void {
        for (let i = 0; i < this.inputCubes.length; i++) {
            const value = inputs ? inputs[i] : 0;
            const cube = this.inputCubes[i];
            if (cube) {
                const emissiveColor = new THREE.Color(0xbb86fc).multiplyScalar(value);
                (cube.material as THREE.MeshStandardMaterial).emissive.set(emissiveColor);
                (cube.material as THREE.MeshStandardMaterial).color.set(value > 0.5 ? 0xffffff : 0xbb86fc);
            }
        }
    
        if (nnType === 'darwin') {
             if (network instanceof NN_darwin_independent) {
                const individual = individualToUpdate || network.bestNetwork;
                if (!individual || !individual.networks) return;

                individual.networks.forEach((net: any, netIndex: number) => {
                    for (const neuron of net.neurons.values()) {
                        const uniqueNeuronKey = `${netIndex}-${neuron.id}`;
                        const mesh = this.neuronIdToMeshMap.get(uniqueNeuronKey);
                        if(mesh) {
                            const value = neuron.output || 0;
                            const emissiveColor = new THREE.Color(0xbb86fc).multiplyScalar(value);
                            (mesh.material as THREE.MeshStandardMaterial).emissive.set(emissiveColor);
                        }
                    }
                });

                const neuronOutputs = new Map<string | number, number>();
                if (inputs) {
                    for(let i=0; i<inputs.length; i++) neuronOutputs.set(-(i+1), inputs[i]);
                }
                individual.networks.forEach((net: any, netIndex: number) => {
                    for (const neuron of net.neurons.values()) {
                        const uniqueNeuronKey = `${netIndex}-${neuron.id}`;
                        neuronOutputs.set(uniqueNeuronKey, neuron.output || 0);
                    }
                });
                
                for (const line of this.connectionLines) {
                    const lineMaterial = line.material as THREE.LineBasicMaterial;
                    const sourceNeuronOutput = neuronOutputs.get(line.userData.from) || 0;
                    const isFiring = sourceNeuronOutput > 0.5;

                    if (isFiring) {
                        const intensity = Math.max(0, (sourceNeuronOutput - 0.5) * 2);
                        const brightness = 0.3 + intensity * 0.7;
                        lineMaterial.color.setRGB(brightness, brightness, brightness);
                        lineMaterial.opacity = 0.4 + intensity * 0.6;
                    } else {
                        const weight = line.userData.weight;
                        const color = weight > 0 ? 0x03dac6 : 0xfc6289;
                        lineMaterial.color.set(color);
                        lineMaterial.opacity = 0.08;
                    }
                }
             } else if (network instanceof NN_darwin_shared) {
                const individual = individualToUpdate || network.bestNetwork;
                const net = individual.network;
                if (!net || !net.neurons) return;

                const neuronOutputs = new Map<string | number, number>();
                if (inputs) {
                    for (let i = 0; i < inputs.length; i++) neuronOutputs.set(-(i + 1), inputs[i]);
                }

                for (const neuron of net.neurons.values()) {
                    const mesh = this.neuronIdToMeshMap.get(neuron.id);
                    const value = neuron.output || 0;
                    neuronOutputs.set(neuron.id, value);
                    if (mesh) {
                        const emissiveColor = new THREE.Color(0xbb86fc).multiplyScalar(value);
                        (mesh.material as THREE.MeshStandardMaterial).emissive.set(emissiveColor);
                    }
                }

                for (const line of this.connectionLines) {
                    const lineMaterial = line.material as THREE.LineBasicMaterial;
                    const sourceNeuronOutput = neuronOutputs.get(line.userData.from) || 0;
                    const isFiring = sourceNeuronOutput > 0.5;

                    if (isFiring) {
                        const intensity = Math.max(0, (sourceNeuronOutput - 0.5) * 2);
                        const brightness = 0.3 + intensity * 0.7;
                        lineMaterial.color.setRGB(brightness, brightness, brightness);
                        lineMaterial.opacity = 0.4 + intensity * 0.6;
                    } else {
                        const weight = line.userData.weight;
                        const color = weight > 0 ? 0x03dac6 : 0xfc6289;
                        lineMaterial.color.set(color);
                        lineMaterial.opacity = 0.08;
                    }
                }
             }

        } else { // Backpropagation or Convolutional
            const bpNet = network as NN_Backpropagation | NN_Convolutional;
            for (let i = 0; i < bpNet.layers.length; i++) {
                for (let j = 0; j < (bpNet.layers[i] as any[]).length; j++) {
                    const neuron = (bpNet.layers[i] as any[])[j];
                    const mesh = this.neuronMeshes[i][j];
                    if (mesh && neuron) {
                        const value = neuron.output;
                        const emissiveColor = new THREE.Color(0xbb86fc).multiplyScalar(value || 0);
                        (mesh.material as THREE.MeshStandardMaterial).emissive.set(emissiveColor);
                    }
                }
            }

            if (bpNet instanceof NN_Convolutional) {
                for (let i = 0; i < bpNet.filters.length; i++) {
                    for (let f = 0; f < bpNet.filters[i].length; f++) {
                        const filterDim = bpNet.convLayersConfig[i].filterSize * 2 + 1;
                        // For now, only visualize the first input channel's weights for simplicity
                        for (let w = 0; w < filterDim * filterDim; w++) {
                            const mesh = this.filterKernelCubes[i]?.[f]?.[w];
                            if (mesh) {
                                const weight = bpNet.filters[i][f].weights[w];
                                const mat = mesh.material as THREE.MeshStandardMaterial;
                                mat.color.set(weight > 0 ? 0x03dac6 : 0xfc6289);
                            }
                        }
                    }
                }
            }
            
            let lineIndex = 0;
            for (let i = 0; i < bpNet.layers.length; i++) {
                const currentLayer = bpNet.layers[i] as any[];
                const sourceOutputs = (i === 0) ? inputs : (bpNet.layers[i - 1] as any[]).map(n => n.output);
        
                for (let j = 0; j < currentLayer.length; j++) {
                    const neuron = currentLayer[j];
                    if(!neuron) continue;
                    
                    for (let k = 0; k < neuron.weights.length; k++) {
                        if (lineIndex >= this.connectionLines.length) break;
                        const line = this.connectionLines[lineIndex];
                        const lineMaterial = line.material as THREE.LineBasicMaterial;
                        let sourceNeuronOutput = 0;
                        if (sourceOutputs) {
                            const sourceNeuronIndex = neuron.inputIndices ? neuron.inputIndices[k] : k;
                            if (sourceOutputs[sourceNeuronIndex] !== undefined) {
                               sourceNeuronOutput = sourceOutputs[sourceNeuronIndex];
                            }
                        }
                        
                        const isFiring = i > 0 && sourceNeuronOutput > 0.5;
        
                        if (isFiring) {
                            const intensity = Math.max(0, (sourceNeuronOutput - 0.5) * 2);
                            const brightness = 0.3 + intensity * 0.7;
                            lineMaterial.color.setRGB(brightness, brightness, brightness);
                            lineMaterial.opacity = 0.4 + intensity * 0.6;
                        } else {
                            const weight = neuron.weights[k];
                            const color = weight > 0 ? 0x03dac6 : 0xfc6289;
                            lineMaterial.color.set(color);
                            lineMaterial.opacity = 0.08;
                        }
                        lineIndex++;
                    }
                }
            }
        }
    }
    
    public onWindowResize(canvasContainer: HTMLElement): void {
        if (!canvasContainer) return;
        this.camera.aspect = canvasContainer.clientWidth / canvasContainer.clientHeight;
        this.camera.updateProjectionMatrix();
        this.renderer.setSize(canvasContainer.clientWidth, canvasContainer.clientHeight);
    }
    
    private getGridDimensions(neuronCount: number): { rows: number; cols: number } {
        if (neuronCount <= 0) return { rows: 0, cols: 0 };
        let cols = Math.ceil(Math.sqrt(neuronCount));
        while (cols > 1 && neuronCount % cols !== 0) {
            cols--;
        }
        const rows = neuronCount / cols;
        return (rows > cols) ? { rows: cols, cols: rows } : { rows, cols };
    }

    private createTextSprite(text: string): THREE.Sprite {
        const fontface = 'Arial';
        const fontsize = 48;
        const canvas = document.createElement('canvas');
        const context = canvas.getContext('2d')!;
        context.font = `Bold ${fontsize}px ${fontface}`;
        const metrics = context.measureText(text);
        const textWidth = metrics.width;
        canvas.width = textWidth;
        canvas.height = fontsize * 1.2;
        context.font = `Bold ${fontsize}px ${fontface}`;
        context.fillStyle = 'rgba(230, 230, 230, 0.9)';
        context.textAlign = 'center';
        context.textBaseline = 'middle';
        context.fillText(text, canvas.width / 2, canvas.height / 2);
        const texture = new THREE.CanvasTexture(canvas);
        texture.needsUpdate = true;
        const spriteMaterial = new THREE.SpriteMaterial({ map: texture, transparent: true });
        const sprite = new THREE.Sprite(spriteMaterial);
        const spriteScale = 1;
        sprite.scale.set(spriteScale, spriteScale * (canvas.height / canvas.width), 1);
        return sprite;
    }

    public logCameraState(): void {
        const pos = this.camera.position;
        const target = this.controls.target;
        console.log('// Um diese Kameraansicht festzulegen, ersetzen Sie die anfänglichen Kameraeinstellungen in `init3D` durch:');
        console.log(`this.camera.position.set(${pos.x.toFixed(3)}, ${pos.y.toFixed(3)}, ${pos.z.toFixed(3)});`);
        console.log(`this.controls.target.set(${target.x.toFixed(3)}, ${target.y.toFixed(3)}, ${target.z.toFixed(3)});`);
    }

    public animate(): void {
        requestAnimationFrame(() => this.animate());
        this.controls.update();
        if (this.directionalLight) {
            this.directionalLight.position.copy(this.camera.position);
        }
        this.renderer.render(this.scene, this.camera);
    }
}
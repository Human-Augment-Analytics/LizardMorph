import { identifyToepadPoints } from "../services/ToepadRegions";
import { CardReader } from "../components/CardReader";
import type { CardResult } from "../services/CardReader";
import React, { Component, createRef } from "react";
import * as d3 from "d3";

import type { Point } from "../models/Point";
import type { ImageSet } from "../models/ImageSet";
import type { ProcessedImage } from "../models/ProcessedImage";
import type { UploadHistoryItem } from "../models/UploadHistoryItem";
import type { ScaleSettings } from "../models/ScaleSettings";
import type { Measurement } from "../models/Measurement";
import type { LizardViewType } from "../components/LandingPage";
import type { BoundingBox } from "../models/AnnotationsData";

import { LandmarkLeaveWarning } from "../components/LandmarkLeaveWarning";
import { Header } from "../components/Header";
import { NavigationControls } from "../components/NavigationControls";
import { ImageVersionControls } from "../components/ImageVersionControls";
import { HistoryPanel } from "../components/HistoryPanel";
import { MeasurementsAndScalePanel } from "../components/MeasurementsAndScalePanel";
import { SessionInfo } from "../components/SessionInfo";
import { getMainViewStyles } from "./MainView.style";
import { ThemeContext } from "../contexts/theme";
import { SVGViewer, computeZoomTransformForCrop } from "../components/SVGViewer";
import type { ToepadRegion } from "../services/ToepadRegions";
import { ApiService } from "../services/ApiService";
import { SessionService } from "../services/SessionService";
import { extractIdFromImageUrl } from "../services/IdOcrService";
import { ExportService } from "../services/ExportService";
import { FreePredictorPanel } from "../components/FreePredictorPanel";
import { ToepadPanels } from "../components/ToepadPanels";
import type { PredictorMeta } from "../services/ApiService";
import type { ReviewStatus } from "../models/UploadHistoryItem";
import { determineInitialReviewStatus } from "../services/ReviewStatusService";

interface MainState {
  editRevision: number;
  exportedRevision: number;
  currentImageIndex: number;
  images: ProcessedImage[];
  needsScaling: boolean;
  currentImageURL: string | null;
  loading: boolean;
  imageWidth: number;
  imageHeight: number;
  scatterData: Point[];
  downloadData: Point[];
  dataError: Error | null;
  dataLoading: boolean;
  imageFilename: string | null;
  dataFetched: boolean;
  selectedImageVersion: "original" | "inverted" | "color_contrasted";
  selectedPoint: Point | null;
  originalScatterData: Point[];
  uploadHistory: UploadHistoryItem[];
  imageSet: ImageSet;
  lizardCount: number;
  zoomTransform: d3.ZoomTransform;
  activeToepadSlotLabel: string | null;
  scaleSettings: ScaleSettings;
  measurements: Measurement[];
  isEditMode: boolean;
  sessionReady: boolean;
  uploadProgress: { [key: string]: number };
  onPointSelect: (point: Point | null) => void;
  onScatterDataUpdate: (
    scatterData: Point[],
    originalScatterData: Point[]
  ) => void;
  isMeasurementsAndScaleModalOpen: boolean;
  isClearHistoryModalOpen: boolean;
  isDeletePredictorModalOpen: boolean;
  toepadPredictorType: string;
  currentBoundingBoxes: BoundingBox[];
  availablePredictors: PredictorMeta[];
  freePredictorId: string | null;
  predictorsLoading: boolean;
  predictorsError: string | null;
  isFreePredictorPanelOpen: boolean;
  selectedModelName: string | null;
  isToepadGridOn: boolean;
  isHistoryCollapsed: boolean;
}

interface MainProps {
  selectedViewType: LizardViewType;
  modelId?: string;
  onNavigateHome?: () => void;
}

export class MainView extends Component<MainProps, MainState> {
  static contextType = ThemeContext;
  declare context: React.ContextType<typeof ThemeContext>;
  readonly svgRef = createRef<SVGSVGElement>();
  readonly zoomRef = createRef<d3.ZoomBehavior<SVGSVGElement, unknown>>();
  readonly svgViewerRef = createRef<SVGViewer>();
  state: MainState = {
    editRevision: 0,
    exportedRevision: 0,
    currentImageIndex: 0,
    images: [],
    needsScaling: true,
    currentImageURL: null,
    loading: false,
    imageWidth: 0,
    imageHeight: 0,
    scatterData: [],
    downloadData: [],
    dataError: null,
    dataLoading: false,
    imageFilename: null,
    dataFetched: false,
    selectedImageVersion: "original",
    selectedPoint: null,
    originalScatterData: [],
    uploadHistory: [],
    imageSet: {
      original: "",
      inverted: "",
      color_contrasted: "",
    },
    lizardCount: 0,
    zoomTransform: d3.zoomIdentity,
    activeToepadSlotLabel: null,
    scaleSettings: {
      pointAId: 0,
      pointBId: 1,
      value: 10,
      units: "mm",
    },
    measurements: [],
    isEditMode: false,
    sessionReady: false,
    uploadProgress: {},
    onPointSelect: () => {},
    onScatterDataUpdate: () => {},
    isMeasurementsAndScaleModalOpen: false,
    isClearHistoryModalOpen: false,
    isDeletePredictorModalOpen: false,
    toepadPredictorType: "toe",
    currentBoundingBoxes: [],
    availablePredictors: [],
    freePredictorId: null,
    predictorsLoading: false,
    predictorsError: null,
    isFreePredictorPanelOpen: this.props.selectedViewType === "free",
    selectedModelName: null,
    isToepadGridOn: false,
    isHistoryCollapsed: false,
  };
  componentDidMount(): void {
    if (typeof window !== "undefined") {
      window.addEventListener("keydown", this.handleGlobalKeyDown);
    }
    this.initializeApp();
  }

  componentWillUnmount(): void {
    if (typeof window !== "undefined") {
      window.removeEventListener("keydown", this.handleGlobalKeyDown);
    }
    if (this.intervalId) {
      clearInterval(this.intervalId);
    }
  }
  private async initializeApp(): Promise<void> {
    try {
      console.log("Initializing ML-Morph Web app...");

      // Initialize session management (will reuse existing session if available)
      await ApiService.initialize();

      if (this.props.selectedViewType === "custom") {
        if (!this.props.modelId) {
          throw new Error("No custom model was selected.");
        }
        const models = await ApiService.getModels();
        const selectedModel = models.find((model) => model.id === this.props.modelId);
        if (!selectedModel) {
          throw new Error(`Custom model '${this.props.modelId}' was not found.`);
        }
        this.setState({ selectedModelName: selectedModel.name });
      }

      // Mark session as ready
      this.setState({ sessionReady: true });
      console.log("Session initialized successfully");

      if (this.props.selectedViewType === "free") {
        await this.refreshPredictors();
      }

      console.log("Initialized view type:", this.props.selectedViewType);
      
      this.fetchUploadedFiles();
      this.countUniqueImages();
    } catch (error) {
      console.error("Failed to initialize app:", error);
      // Show error to user or handle gracefully
      this.setState({
        dataError:
          error instanceof Error
            ? error
            : new Error("Failed to initialize session"),
        sessionReady: false,
      });
    }
  }

  private intervalId: NodeJS.Timeout | null = null;

  // Effect to count unique images in upload folder
  componentDidUpdate(prevProps: MainProps, prevState: MainState): void {
    // If view type changed, we might want to auto-select the first image for the new view
    // but we'll handle that in a separate initialization/fetch logic or just let the user click.
    // The key is to STOP destructive filtering here.

    if (
      prevProps.selectedViewType !== this.props.selectedViewType &&
      this.props.selectedViewType === "free"
    ) {
      this.refreshPredictors();
    }
    
    if (prevState.images.length !== this.state.images.length) {
      this.countUniqueImages();
    }

    if (
      prevState.currentImageURL !== this.state.currentImageURL &&
      this.state.currentImageURL
    ) {
      this.loadImage();
    }

    if (
      this.state.currentImageURL &&
      this.state.imageWidth &&
      this.state.imageHeight &&
      (prevState.currentImageURL !== this.state.currentImageURL ||
        prevState.imageWidth !== this.state.imageWidth ||
        prevState.imageHeight !== this.state.imageHeight ||
        this.state.needsScaling)
    ) {
      this.renderSVG();
    }
  }

  private readonly refreshPredictors = async (): Promise<void> => {
    try {
      this.setState({ predictorsLoading: true, predictorsError: null });
      const predictors = await ApiService.listPredictors();
      this.setState((prev) => {
        const stillValid =
          prev.freePredictorId &&
          predictors.some((p) => p.id === prev.freePredictorId);
        return {
          availablePredictors: predictors,
          freePredictorId: stillValid ? prev.freePredictorId : null,
        };
      });
    } catch (e) {
      console.error("refreshPredictors error:", e);
      this.setState({
        predictorsError: e instanceof Error ? e.message : "Failed to load predictors",
      });
    } finally {
      this.setState({ predictorsLoading: false });
    }
  };

  private readonly handleUploadFreePredictor = async (file: File): Promise<void> => {
    try {
      this.setState({ predictorsLoading: true, predictorsError: null });
      const meta = await ApiService.uploadPredictor(file);
      const predictors = await ApiService.listPredictors();
      this.setState({
        availablePredictors: predictors,
        freePredictorId: meta.id,
      });
    } catch (e) {
      this.setState({
        predictorsError: e instanceof Error ? e.message : "Failed to upload predictor",
      });
    } finally {
      this.setState({ predictorsLoading: false });
    }
  };

  private readonly handleDeleteSelectedFreePredictor = (): void => {
    const id = this.state.freePredictorId;
    if (!id) return;
    this.setState({ isDeletePredictorModalOpen: true });
  };

  private readonly handleCloseDeletePredictorModal = (): void => {
    this.setState({ isDeletePredictorModalOpen: false });
  };

  private readonly executeDeleteSelectedFreePredictor = async (): Promise<void> => {
    const id = this.state.freePredictorId;
    if (!id) return;
    this.setState({ isDeletePredictorModalOpen: false, predictorsLoading: true, predictorsError: null });
    try {
      await ApiService.deletePredictor(id);
      const predictors = await ApiService.listPredictors();
      this.setState({ availablePredictors: predictors, freePredictorId: null });
    } catch (e) {
      this.setState({
        predictorsError: e instanceof Error ? e.message : "Failed to delete predictor",
      });
    } finally {
      this.setState({ predictorsLoading: false });
    }
  };

  private readonly handleFreeAutoplace = async (): Promise<void> => {
    const filename = this.state.imageFilename;
    const predictorId = this.state.freePredictorId;
    if (!filename || !predictorId) return;

    try {
      this.setState({ dataLoading: true, dataError: null });
      const result = await ApiService.freeAutoplace(filename, predictorId);
      const coords = (result.coords ?? []) as Point[];
      this.setState((prevState) => ({
        editRevision: prevState.editRevision + 1,
        scatterData: coords,
        originalScatterData: JSON.parse(JSON.stringify(coords)),
        needsScaling: true,
        selectedPoint: null,
        currentBoundingBoxes: result.bounding_boxes || [],
      }));
    } catch (e) {
      this.setState({
        dataError: e instanceof Error ? e : new Error("Auto-place failed"),
      });
    } finally {
      this.setState({ dataLoading: false });
    }
  };
  private readonly countUniqueImages = (): void => {
    this.setState((prevState) => {
      const uniqueImages = new Set(prevState.images.map((img) => img.name));
      return { lizardCount: uniqueImages.size };
    });
  };

  private readonly handleUpload = async (
    e: React.ChangeEvent<HTMLInputElement>
  ): Promise<void> => {
    const files = e.target.files;
    if (!files || files.length === 0 || this.state.loading) return;

    if (this.props.selectedViewType === "toepads") {
      // The backend converts every extension to .jpg. Reserve both source
      // and export names before starting any of the parallel uploads.
      const names = new Set([
        ...this.state.uploadHistory.map(item => item.name),
        ...this.state.images.map(image => image.sourceName ?? image.name),
      ].map(name => ExportService.baseName(name).toLowerCase()));
      for (const file of Array.from(files)) {
        const stem = ExportService.baseName(file.name).toLowerCase();
        if (names.has(stem)) {
          this.setState({ dataError: new Error(`Duplicate specimen name: ${file.name}. Rename the scan before uploading.`) });
          return;
        }
        names.add(stem);
      }
    }

    this.setState({ loading: true, dataLoading: true, dataError: null });
    
    // Initialize progress for all files and add them to history
    const initialProgress: { [key: string]: number } = {};
    const newHistoryItems: UploadHistoryItem[] = [];
    
    Array.from(files).forEach(file => {
      initialProgress[file.name] = 0;
      newHistoryItems.push({
        name: file.name,
        timestamp: "Uploading...",
        index: -1,
        viewType: this.props.selectedViewType,
      });
    });
    
    this.setState((prevState) => ({
      uploadProgress: initialProgress,
      uploadHistory: [...prevState.uploadHistory, ...newHistoryItems],
    }));

    Promise.allSettled(
      Array.from(files).map(async (file) => {
        try {
          // Update progress to 25% when starting upload
          this.setState((prevState) => ({
            uploadProgress: {
              ...prevState.uploadProgress,
              [file.name]: 25,
            },
          }));

          // Upload the file (replace with your actual upload logic)
          const results = await ApiService.uploadMultipleImages(
            [file], 
            this.props.selectedViewType,
            this.props.selectedViewType === "toepads" ? this.state.toepadPredictorType : undefined,
            this.props.modelId
          );
          
          // Check if we got a valid result
          if (!results || results.length === 0) {
            throw new Error(`Failed to process image: ${file.name}`);
          }
          
          const result = results[0];
          
          // Validate result has required properties
          if (!result || !result.name) {
            throw new Error(`Invalid result for image: ${file.name}`);
          }
          if (result.error) {
            throw new Error(`Failed to process ${file.name}: ${result.error}`);
          }
          
          // Update progress to 50% after upload
          this.setState((prevState) => ({
            uploadProgress: {
              ...prevState.uploadProgress,
              [file.name]: 50,
            },
          }));

          // Process the uploaded image immediately
          const imageSets = await ApiService.fetchImageSet(result.name);
          
          // Update progress to 75% after fetching image set
          this.setState((prevState) => ({
            uploadProgress: {
              ...prevState.uploadProgress,
              [file.name]: 75,
            },
          }));

          // Validate coords exist
          if (!result.coords || !Array.isArray(result.coords)) {
            throw new Error(`No coordinates found for image: ${file.name}`);
          }
          
          const rawPoints = result.coords.map((coord, index: number) => ({
            ...coord,
            id: coord.id !== undefined ? coord.id : index + 1,
          }));
          const coords = this.props.selectedViewType === "toepads"
            ? identifyToepadPoints(rawPoints, result.bounding_boxes ?? [])
            : rawPoints;

          const initialStatus = determineInitialReviewStatus(
            this.props.selectedViewType,
            result.bounding_boxes
          );

          const processedImage: ProcessedImage = {
            name: result.name,
            model_provenance: result.model_provenance,
            coords: coords,
            originalCoords: JSON.parse(JSON.stringify(coords)),
            imageSets,
            timestamp: new Date().toLocaleString(),
            boundingBoxes: result.bounding_boxes || [],
            reviewStatus: this.props.selectedViewType === "toepads" ? initialStatus : undefined,
          };
          
          console.log("Processed image with bounding boxes:", {
            name: processedImage.name,
            boundingBoxes: processedImage.boundingBoxes,
            boundingBoxesCount: processedImage.boundingBoxes?.length || 0
          });

          // Update progress to 100% when processing is complete
          this.setState((prevState) => ({
            uploadProgress: {
              ...prevState.uploadProgress,
              [file.name]: 100,
            },
          }));

          // Update state for each processed image as it finishes
          this.setState((prevState) => {
            const updatedImages = [...prevState.images, processedImage];
            
            // Update the history item for this file
            const updatedHistory = prevState.uploadHistory.map(item => 
              item.name === file.name 
                ? {
                    name: processedImage.name,
                    timestamp: processedImage.timestamp,
                    index: updatedImages.length - 1,
                    viewType: this.props.selectedViewType,
                    reviewStatus: processedImage.reviewStatus,
                  }
                : item
            );
            return {
              ...prevState,
              images: updatedImages,
              uploadHistory: updatedHistory,
              currentImageIndex:
                prevState.images.length === 0 ? 0 : prevState.currentImageIndex,
              imageFilename:
                prevState.images.length === 0
                  ? processedImage.name
                  : prevState.imageFilename,
              originalScatterData:
                prevState.images.length === 0
                  ? processedImage.originalCoords
                  : prevState.originalScatterData,
              scatterData:
                prevState.images.length === 0
                  ? processedImage.coords
                  : prevState.scatterData,
              imageSet:
                prevState.images.length === 0
                  ? processedImage.imageSets
                  : prevState.imageSet,
              currentImageURL:
                prevState.images.length === 0
                  ? processedImage.imageSets.original
                  : prevState.currentImageURL,
              needsScaling:
                prevState.images.length === 0 ? true : prevState.needsScaling,
              dataFetched:
                prevState.images.length === 0 ? true : prevState.dataFetched,
              selectedPoint:
                prevState.images.length === 0 ? null : prevState.selectedPoint,
              currentBoundingBoxes:
                prevState.images.length === 0
                  ? (processedImage.boundingBoxes || [])
                  : prevState.currentBoundingBoxes,
            };
          });

          // OCR may finish after another specimen has been selected.
          if (this.props.selectedViewType === "toepads") {
            try {
              const idBox = processedImage.boundingBoxes?.find(
                (b) => b.label?.toLowerCase() === "id"
              );
              const idBoxPx = idBox
                ? { left: idBox.left, top: idBox.top, width: idBox.width, height: idBox.height }
                : undefined;

              // Prefer in-browser Tesseract on the ID crop (no server RAM / no tesseract apt).
              let idResult = idBoxPx
                ? await extractIdFromImageUrl(processedImage.imageSets.original, idBoxPx)
                : { success: false as const, error: "no_id_box" };

              if ((!idResult.success || !idResult.id) && idBoxPx) {
                idResult = await ApiService.extractId(result.name, idBoxPx);
              }
              if ((!idResult.success || !idResult.id) && !idBoxPx) {
                idResult = await ApiService.extractId(result.name, undefined);
              }

              if (idResult.success && idResult.id) {
                console.log("Extracted ID:", idResult.id, "confidence:", idResult.confidence);

                const confidence = idResult.confidence ?? 0;
                const extractedId = idResult.id;

                this.setState(prev => ({
                  images: prev.images.map(image => image.imageSets === imageSets
                    ? { ...image, extractedId, extractedIdConfidence: confidence }
                    : image),
                }));
              }
            } catch (idErr) {
              console.warn("Failed to extract ID:", idErr);
            }
          }
        } catch (err) {
          console.error(`Error processing ${file.name}:`, err);
          // Update progress to show error state
          this.setState((prevState) => ({
            uploadHistory: prevState.uploadHistory.filter(item =>
              item.name !== file.name || item.timestamp !== "Uploading..."
            ),
            uploadProgress: {
              ...prevState.uploadProgress,
              [file.name]: -1, // Use -1 to indicate error state
            },
          }));
          throw err;
        }
      })
    ).then((outcomes) => {
      const failure = outcomes.find(
        (outcome): outcome is PromiseRejectedResult => outcome.status === "rejected"
      );
      if (failure) console.error("Upload error:", failure.reason);
      this.setState((prevState) => ({
        dataError: !failure
          ? prevState.dataError
          : failure.reason instanceof Error ? failure.reason : new Error("Upload failed"),
        loading: false,
        dataLoading: false,
        uploadProgress: {},
      }));
    });
  };
  // This loads the image when the currentImageURL changes
  private readonly loadImage = (): void => {
    if (this.state.currentImageURL) {
      const img = new Image();
      const url = this.state.currentImageURL;

      img.onload = () => {
        if (url !== this.state.currentImageURL) return;
        console.log(
          "Image loaded successfully, dimensions:",
          img.width,
          "x",
          img.height
        );
        this.setState({
          imageWidth: img.width,
          imageHeight: img.height,
          dataLoading: false,
          dataError: null,
          needsScaling: true, // Reset scaling flag when new image is loaded, forcing recalculation
        });
      };

      img.onerror = (e) => {
        if (url !== this.state.currentImageURL) return;
        console.error("Failed to load image:", e);
        this.setState({
          dataError: new Error(
            "Failed to load image. Please select or upload a valid file."
          ),
          dataLoading: false,
          currentImageURL: null,
        });
      };

      // Set src after defining handlers
      img.src = this.state.currentImageURL;
    }
  };

  // Renders SVG only when necessary and preserves zoom state
  private readonly renderSVG = (): void => {
    if (
      this.state.currentImageURL &&
      this.state.imageWidth &&
      this.state.imageHeight
    ) {
      console.log(
        "Rendering SVG with image dimensions:",
        this.state.imageWidth,
        "x",
        this.state.imageHeight
      );

      const svg = d3.select<SVGSVGElement, unknown>(this.svgRef.current!);
      svg.selectAll("*").remove(); // Clear SVG first to prevent duplication

      // Calculate dimensions maintaining aspect ratio
      const windowHeight = window.innerHeight - window.innerHeight * 0.2;
      const width =
        windowHeight * (this.state.imageWidth / this.state.imageHeight);
      const height = windowHeight;

      svg.attr("width", width).attr("height", height);

      // Calculate scaling factors
      const xScale = width / this.state.imageWidth;
      const yScale = height / this.state.imageHeight;

      console.log("Scaling factors:", xScale, yScale);

      // Define scaling functions
      if (this.state.needsScaling) {
        console.log("Scaling scatter data to match SVG dimensions");

        // Only calculate scale once per image load
        const scaleX = d3
          .scaleLinear()
          .domain([0, this.state.imageWidth])
          .range([0, width]);

        const scaleY = d3
          .scaleLinear()
          .domain([0, this.state.imageHeight])
          .range([0, height]);

        // Store scales in refs (simulated with state for this conversion)
        this.setState((prevState) => ({
          ...prevState,
          needsScaling: false,
        })); // Always scale from original coordinates
        this.setState((prevState) => {
          const scaledData = prevState.originalScatterData.map((point) => {
            if (typeof point.x === "number" && typeof point.y === "number") {
              return {
                ...point,
                x: scaleX(point.x),
                y: scaleY(point.y),
              };
            } else {
              console.error("Invalid point data:", point);
              // Return a default value to avoid crashing
              return { ...point, x: 0, y: 0 };
            }
          });

          if (scaledData.length > 0) {
            console.log(
              "First original point:",
              prevState.originalScatterData[0]
            );
            console.log("First scaled data point:", scaledData[0]);
          }

          return { scatterData: scaledData, needsScaling: false };
        });
      }

      // Create container for zoom behavior
      const zoomContainer = svg.append("g").attr("class", "zoom-container");

      // Add image to the zoom container
      zoomContainer
        .append("image")
        .attr("class", "background-img")
        .attr("href", this.state.currentImageURL)
        .attr("x", 0)
        .attr("y", 0)
        .attr("width", width)
        .attr("height", height)
        .attr("preserveAspectRatio", "xMidYMid slice");

      // Add scatter points to the zoom container
      const scatterPlotGroup = zoomContainer
        .append("g")
        .attr("class", "scatter-points");

      const pointGroups = scatterPlotGroup
        .selectAll("g")
        .data(this.state.scatterData)
        .enter()
        .append("g");

      pointGroups.each((d, i, nodes) => {
        const g = d3.select(nodes[i]);

        // Add the point
        g.append("circle")
          .attr("cx", d.x)
          .attr("cy", d.y)
          .attr("r", 3)
          .attr(
            "fill",
            this.state.selectedPoint && d.id === this.state.selectedPoint.id
              ? "yellow"
              : "red"
          )
          .attr("stroke", "black")
          .attr(
            "stroke-width",
            this.state.selectedPoint && d.id === this.state.selectedPoint.id
              ? 2
              : 1
          )
          .attr("data-id", d.id)
          .style("cursor", "pointer");

        // Add the number label
        /*
        g.append("text")
          .attr("x", d.x + 5)
          .attr("y", d.y - 5)
          .text(d.id)
          .attr("font-size", "10px")
          .attr("fill", "white")
          .attr("stroke", "black")
          .attr("stroke-width", "0.5px");
        */
      });

      // Add zoom behavior, preserving the current zoom state
      const zoom = d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.5, 20]) // Define the zoom scale extent (min, max). Setting min to 0.5 allows viewing half-size, max 20 allows deep zoom.
        .on("zoom", (event) => {
          zoomContainer.attr("transform", event.transform.toString());
          this.setState({ zoomTransform: event.transform });
        })
        .filter((event: Event) => {
          const mouseEvent = event as MouseEvent;
          // Disable double-click zooming
          if (event.type === "dblclick") {
            event.preventDefault();
            return false;
          }
          return !mouseEvent.button && event.type !== "dblclick";
        });

      // Store the zoom reference for external control
      this.zoomRef.current = zoom;

      // Apply zoom behavior to the SVG
      svg.call(zoom);

      // Always apply the stored transform to preserve zoom state
      if (
        this.state.zoomTransform &&
        this.state.zoomTransform !== d3.zoomIdentity
      ) {
        svg.call(zoom.transform, this.state.zoomTransform);
      }
    }
  };

  // Handle point selection from the table without affecting zoom
  private readonly handlePointSelect = (point: Point | null): void => {
    this.setState({ selectedPoint: point });
  };

  private readonly handleScatterData = async (): Promise<void> => {
    try {
      this.setState({ loading: true });

      const { editRevision } = this.state;
      const result = await ExportService.exportAllData(
        this.state.images,
        this.state.currentImageIndex,
        this.state.scatterData,
        this.state.originalScatterData,
        this.createImageWithPointsBlob,
        this.state.measurements,
        this.state.scaleSettings
      );

      if (result.failedFiles > 0) {
        alert(
          `Some files failed to download: ${result.failedFiles} of ${result.totalFiles}`
        );
      } else {
        this.setState({ exportedRevision: editRevision });
        alert(
          this.props.selectedViewType === "toepads"
            ? `Exported ${result.successfulFiles} specimen(s). See review.csv for landmark review status.`
            : `Successfully downloaded ${result.successfulFiles} TPS file(s) and annotated image(s)`
        );
      }
    } catch (error) {
      alert("An error occurred during download");
      console.error("Download error:", error);
    } finally {
      this.setState({ loading: false });
    }
  };

  private readonly handleClearHistory = (): void => {
    this.setState({ isClearHistoryModalOpen: true });
  };

  private readonly handleCloseClearHistoryModal = (): void => {
    this.setState({ isClearHistoryModalOpen: false });
  };

  private readonly executeClearHistory = async (): Promise<void> => {
    this.setState({ isClearHistoryModalOpen: false, loading: true });

    try {
      // Clear backend session (best-effort, don't block frontend reset)
      try {
        await ApiService.clearHistory();
      } catch (err) {
        console.warn("Backend clear_history failed (continuing with frontend reset):", err);
      }

      // Clear client session token cache
      SessionService.clearSession();
      
      // Reset all frontend state completely
      this.setState((prevState) => ({
        exportedRevision: prevState.editRevision,
        uploadHistory: [],
        images: [],
        uploadProgress: {},
        currentImageIndex: 0,
        scatterData: [],
        originalScatterData: [],
        imageSet: {
          original: "",
          inverted: "",
          color_contrasted: "",
        },
        currentImageURL: null,
        imageFilename: null,
        imageWidth: 0,
        imageHeight: 0,
        dataFetched: false,
        lizardCount: 0,
        currentBoundingBoxes: [],
        selectedPoint: null,
        activeToepadSlotLabel: null,
        zoomTransform: d3.zoomIdentity,
        measurements: [],
        downloadData: [],
        selectedImageVersion: "original",
        dataError: null,
      }));

      // Start fresh session
      try {
        await SessionService.initializeSession();
      } catch {
        // Non-blocking
      }
    } catch (error) {
      console.error("Clear history error:", error);
    } finally {
      this.setState({ loading: false });
    }
  };

  // Helper method to create image with points overlay as blob
  private createImageWithPointsBlob = async (
    imageIndex: number,
    imageName: string
  ): Promise<Blob> => {
    return new Promise((resolve, reject) => {
      try {
        const canvas = document.createElement("canvas");
        const ctx = canvas.getContext("2d")!;

        // Determine which image and coordinates to use
        const imageData =
          imageIndex === this.state.currentImageIndex
            ? {
                imageUrl: this.state.currentImageURL!,
                coords: this.state.originalScatterData,
                width: this.state.imageWidth,
                height: this.state.imageHeight,
              }
            : {
                imageUrl: this.state.images[imageIndex].imageSets.original,
                coords:
                  this.state.images[imageIndex].originalCoords ||
                  this.state.images[imageIndex].coords,
                width: 0, // Will be set when image loads
                height: 0, // Will be set when image loads
              };

        const img = new Image();
        img.crossOrigin = "anonymous";

        img.onload = () => {
          try {
            // Set canvas dimensions to match original image
            canvas.width =
              imageIndex === this.state.currentImageIndex
                ? imageData.width
                : img.width;
            canvas.height =
              imageIndex === this.state.currentImageIndex
                ? imageData.height
                : img.height;

            // Draw the background image
            ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

            // Draw each point
            ctx.fillStyle = "red";
            ctx.strokeStyle = "black";
            ctx.lineWidth = 1;

            imageData.coords.forEach((point) => {
              // Use original coordinates directly since we're working with original image dimensions
              const x = point.x;
              const y = point.y;

              ctx.beginPath();
              ctx.arc(x, y, 5, 0, 2 * Math.PI);
              ctx.fill();
              ctx.stroke();

              // Reset styles for next point
              ctx.fillStyle = "red";
              ctx.strokeStyle = "black";
              ctx.lineWidth = 1;
            });

            // Convert canvas to blob
            canvas.toBlob((blob) => {
              if (blob) {
                resolve(blob);
              } else {
                reject(new Error("Failed to create blob from canvas"));
              }
            }, "image/png");
          } catch (error) {
            reject(error);
          }
        };

        img.onerror = () => {
          reject(new Error(`Failed to load image: ${imageName}`));
        };

        // Set image source
        img.src = imageData.imageUrl;
      } catch (error) {
        reject(error);
      }
    });
  };

  // Handle changing to a different image in the set
  private readonly changeCurrentImage = (index: number): void => {
    this.setState((prevState) => {
      if (index < 0 || index >= prevState.images.length) return prevState;
      const updatedImages = prevState.images.map((image, i) =>
        i === prevState.currentImageIndex
          ? { ...image, coords: prevState.scatterData, originalCoords: prevState.originalScatterData }
          : image
      );

      // Load the last-saved state for the new image
      const newImage = updatedImages[index];
      return {
        ...prevState,
        images: updatedImages,
        currentImageIndex: index,
        zoomTransform: d3.zoomIdentity,
        imageFilename: newImage.name,
        imageSet: newImage.imageSets,
        currentImageURL: newImage.imageSets[prevState.selectedImageVersion] || newImage.imageSets.original,
        needsScaling: true,
        selectedPoint: null,
        activeToepadSlotLabel: null,
        scatterData: newImage.coords,
        originalScatterData: newImage.originalCoords || newImage.coords,
        currentBoundingBoxes: newImage.boundingBoxes || [],
      };
    });
  };
  private readonly fetchUploadedFiles = async (): Promise<void> => {
    try {
      const files = await ApiService.fetchUploadedFiles();

      const validFileNames = new Set(files.map((fileObj) => fileObj.filename));
      this.setState((prevState) => {
        const uploadHistory = prevState.uploadHistory.filter((item) =>
          validFileNames.has(item.name) || prevState.uploadProgress[item.name] !== undefined
        );
        const knownNames = new Set(uploadHistory.map((item) => item.name));

        for (const { filename, view_type } of files) {
          if (knownNames.has(filename)) continue;
          uploadHistory.push({
            name: filename,
            timestamp: "From uploads folder",
            index: -1, // Will be set when loaded
            viewType: view_type === "toepad" ? "toepads" : view_type,
          });
          knownNames.add(filename);
        }
        return { uploadHistory, lizardCount: files.length };
      }, () => {
        // An upload can appear on the server before its response reaches the editor.
        if (this.state.loading || this.state.imageFilename) return;

        const firstInView = this.state.uploadHistory.find(
          (item) => item.viewType === this.props.selectedViewType
        );
        if (firstInView) {
          console.log("Auto-loading first image for current view:", firstInView.name);
          this.loadImageFromUploads(firstInView.name);
        }
      });
    } catch (error) {
      console.log("Error fetching upload directory files:", error);
      this.countUniqueImages();
    }
  };
  private readonly loadImageFromUploads = async (
    filename: string
  ): Promise<void> => {
    if (this.state.loading) return;

    try {
      this.setState({ loading: true, dataLoading: true });

      // Immediately set dataFetched to true to show the UI elements
      this.setState({ dataFetched: true });

      // Check if this file is already loaded in our images array
      const existingIndex = this.state.images.findIndex(
        (img) => img.name === filename
      );
      if (existingIndex >= 0) {
        this.changeCurrentImage(existingIndex);
        this.setState({ loading: false, dataLoading: false });
        return;
      }

      // If not loaded, process it
      const result = await ApiService.processExistingImage(
        filename, 
        this.props.selectedViewType,
        this.props.selectedViewType === "toepads" ? this.state.toepadPredictorType : undefined,
        this.props.modelId
      );
      const imageSets = await ApiService.fetchImageSet(filename);
      const rawPoints = result.coords.map((coord: Point, index: number) => ({
        ...coord,
        id: coord.id !== undefined ? coord.id : index + 1,
      }));
      const coords = this.props.selectedViewType === "toepads"
        ? identifyToepadPoints(rawPoints, result.bounding_boxes ?? [])
        : rawPoints;

      const initialStatus = determineInitialReviewStatus(
        this.props.selectedViewType,
        result.bounding_boxes
      );

      const newImage: ProcessedImage = {
        name: filename,
        model_provenance: result.model_provenance,
        coords: coords,
        originalCoords: JSON.parse(JSON.stringify(coords)),
        imageSets,
        timestamp: "From uploads folder",
        boundingBoxes: result.bounding_boxes || [],
        reviewStatus: this.props.selectedViewType === "toepads" ? initialStatus : undefined,
      };

      this.setState((prevState) => {
        // Keep edits if another request loaded this image while processing was pending.
        if (prevState.images.some((image) => image.name === filename)) return null;
        // Add to images array
        const updatedImages = [...prevState.images, newImage];

        // Update history entry with correct index
        const newHistoryItem: UploadHistoryItem = {
          name: filename,
          timestamp: "From uploads folder",
          index: updatedImages.length - 1,
          viewType: this.props.selectedViewType,
          reviewStatus: this.props.selectedViewType === "toepads" ? initialStatus : undefined,
        };

        const updatedHistory = prevState.uploadHistory.map((item) =>
          item.name === filename ? newHistoryItem : item
        );

        return {
          images: updatedImages,
          uploadHistory: updatedHistory,
          currentImageIndex: updatedImages.length - 1,
          imageFilename: filename,
          zoomTransform: d3.zoomIdentity,
          activeToepadSlotLabel: null,
          scatterData: coords,
          originalScatterData: JSON.parse(JSON.stringify(coords)),
          imageSet: imageSets,
          currentImageURL: imageSets.original,
          needsScaling: true,
          selectedPoint: null,
          currentBoundingBoxes: result.bounding_boxes || [],
        };
      });
    } catch (error) {
      console.error("Error loading image from uploads:", error);
      this.setState((prev) => ({
        uploadHistory: prev.uploadHistory.filter((item) => item.name !== filename),
        lizardCount: Math.max(0, prev.lizardCount - 1),
        dataError: error instanceof Error ? error : new Error("Unknown error"),
      }));
    } finally {
      this.setState({ loading: false, dataLoading: false });
    }
  };

  private readonly handleScatterDataUpdate = (
    scatterData: Point[],
    originalScatterData: Point[]
  ): void => {
    this.setState((prevState) => {
      // Display scaling changes the rendered points while keeping image coordinates intact.
      const previousPoints = prevState.originalScatterData;
      const landmarksChanged = previousPoints !== originalScatterData &&
        (previousPoints.length !== originalScatterData.length ||
          originalScatterData.some((point, index) => {
            const previous = previousPoints[index];
            return point.id !== previous.id || point.x !== previous.x || point.y !== previous.y;
          }));
      const current = prevState.images[prevState.currentImageIndex];
      const invalidate = landmarksChanged && current?.reviewStatus === "verified";
      return {
        scatterData,
        originalScatterData,
        editRevision: prevState.editRevision + Number(landmarksChanged),
        images: landmarksChanged ? prevState.images.map((image, i) =>
          i === prevState.currentImageIndex
            ? { ...image, coords: scatterData, originalCoords: originalScatterData,
                reviewStatus: invalidate ? "needs_review" as const : image.reviewStatus }
            : image
        ) : prevState.images,
        uploadHistory: invalidate ? prevState.uploadHistory.map(item =>
          item.name === current.name ? { ...item, reviewStatus: "needs_review" as const } : item
        ) : prevState.uploadHistory,
      };
    });
  };

  private readonly handleToepadPointsChange = (points: Point[]): void => {
    // SVGViewer synchronizes display coordinates from the image-space edit.
    this.handleScatterDataUpdate(this.state.scatterData, points);
  };

  private readonly saveCard = (imageSets: ImageSet, card: CardResult): void => {
    this.setState(prev => {
      // An asynchronous scan must never attach to a replacement with the same name.
      const index = prev.images.findIndex(image => image.imageSets === imageSets);
      if (index < 0) return null;
      const images = [...prev.images];
      images[index] = { ...images[index], card };
      return { images, editRevision: prev.editRevision + 1 };
    });
  };

  private readonly handleScalingComplete = (): void => {
    this.setState({ needsScaling: false });
  };

  private readonly handleZoomChange = (transform: d3.ZoomTransform): void => {
    this.setState({ zoomTransform: transform });
  };

  private readonly handleScaleSettingsChange = (scaleSettings: ScaleSettings): void => {
    this.setState((prevState) => ({ scaleSettings, editRevision: prevState.editRevision + 1 }));
  };

  private readonly handleMeasurementsChange = (measurements: Measurement[]): void => {
    this.setState((prevState) => ({ measurements, editRevision: prevState.editRevision + 1 }));
  };

  private readonly handleToggleToepadGrid = (): void => {
    this.setState((prevState) => ({ isToepadGridOn: !prevState.isToepadGridOn }));
  };

  private readonly handleToggleHistoryCollapse = (): void => {
    this.setState((prev) => ({ isHistoryCollapsed: !prev.isHistoryCollapsed }));
  };

  private readonly handleToggleEditMode = (): void => {
    this.setState((prevState) => ({ isEditMode: !prevState.isEditMode }));
  };

  private readonly handleZoomToToe = (region: ToepadRegion): void => {
    if (!region.crop) return;

    if (this.state.activeToepadSlotLabel === region.slot.label) {
      // Clicking the already active toepad resets zoom back to default full view
      this.setState({
        activeToepadSlotLabel: null,
        zoomTransform: d3.zoomIdentity,
      });
      return;
    }

    if (this.svgViewerRef.current) {
      const transform = this.svgViewerRef.current.zoomToImageRegion(region.crop);
      if (transform) {
        this.setState({
          activeToepadSlotLabel: region.slot.label,
          zoomTransform: transform,
        });
        return;
      }
    }

    // Fallback if svgViewerRef is not currently available
    const fallbackWidth = 800;
    const fallbackHeight =
      this.state.imageHeight && this.state.imageWidth
        ? fallbackWidth * (this.state.imageHeight / this.state.imageWidth)
        : 600;
    const transform = computeZoomTransformForCrop(
      region.crop,
      this.state.imageWidth,
      this.state.imageHeight,
      fallbackWidth,
      fallbackHeight
    );
    this.setState({
      activeToepadSlotLabel: region.slot.label,
      zoomTransform: transform,
    });
  };

  public readonly handleApproveAndNext = (): void => {
    if (this.state.images.length === 0 || this.state.loading) return;

    this.setState((prevState) => {
      const { currentImageIndex, images, uploadHistory } = prevState;
      const currentImg = images[currentImageIndex];
      if (!currentImg) return prevState;

      const updatedImages = images.map((img, i) =>
        i === currentImageIndex ? { ...img, reviewStatus: "verified" as ReviewStatus } : img
      );
      const updatedHistory = uploadHistory.map((item) =>
        item.name === currentImg.name
          ? { ...item, reviewStatus: "verified" as ReviewStatus }
          : item
      );

      const filtered = updatedImages.filter((img) => {
        const historyItem = updatedHistory.find((h) => h.name === img.name);
        return historyItem?.viewType === this.props.selectedViewType;
      });

      const filteredIdx = filtered.findIndex((img) => img.name === currentImg.name);
      let nextIndex = currentImageIndex;

      if (filteredIdx >= 0 && filteredIdx < filtered.length - 1) {
        const nextImg = filtered[filteredIdx + 1];
        const absoluteIdx = updatedImages.findIndex((img) => img.name === nextImg.name);
        if (absoluteIdx >= 0) {
          nextIndex = absoluteIdx;
        }
      }

      const nextImage = updatedImages[nextIndex];

      return {
        ...prevState,
        images: updatedImages,
        uploadHistory: updatedHistory,
        editRevision: prevState.editRevision + Number(currentImg.reviewStatus !== "verified"),
        zoomTransform: d3.zoomIdentity,
        currentImageIndex: nextIndex,
        imageFilename: nextImage.name,
        scatterData: nextImage.coords,
        originalScatterData: nextImage.originalCoords,
        imageSet: nextImage.imageSets,
        currentImageURL:
          nextImage.imageSets[prevState.selectedImageVersion] ||
          nextImage.imageSets.original,
        needsScaling: true,
        selectedPoint: null,
        activeToepadSlotLabel: null,
        currentBoundingBoxes: nextImage.boundingBoxes || [],
      };
    });
  };

  public readonly handleChangeReviewStatus = (status: ReviewStatus): void => {
    if (this.state.images.length === 0) return;
    this.setState((prevState) => {
      const { currentImageIndex, images, uploadHistory } = prevState;
      const currentImg = images[currentImageIndex];
      if (!currentImg) return prevState;

      const updatedImages = images.map((img, i) =>
        i === currentImageIndex ? { ...img, reviewStatus: status } : img
      );
      const updatedHistory = uploadHistory.map((item) =>
        item.name === currentImg.name ? { ...item, reviewStatus: status } : item
      );

      return {
        ...prevState,
        editRevision: prevState.editRevision + Number(currentImg.reviewStatus !== status),
        images: updatedImages,
        uploadHistory: updatedHistory,
      };
    });
  };

  public readonly handleGlobalKeyDown = (e: KeyboardEvent): void => {
    if (this.props.selectedViewType !== "toepads" || e.repeat || e.defaultPrevented ||
        e.altKey || e.ctrlKey || e.metaKey || e.shiftKey ||
        (typeof document !== "undefined" && document.querySelector('[aria-modal="true"], dialog[open]'))) return;
    const target = e.target as HTMLElement | null;
    if (target) {
      const tagName = target.tagName ? target.tagName.toLowerCase() : "";
      if (
        tagName === "button" || tagName === "a" ||
        tagName === "input" ||
        tagName === "textarea" ||
        tagName === "select" ||
        target.isContentEditable
      ) {
        return;
      }
    }

    if (
      this.state.isMeasurementsAndScaleModalOpen ||
      this.state.isClearHistoryModalOpen ||
      this.state.isDeletePredictorModalOpen ||
      this.state.isFreePredictorPanelOpen ||
      this.state.isEditMode
    ) {
      return;
    }

    if (e.key === "Enter" || e.key === " ") {
      if (this.state.images.length > 0 && !this.state.loading) {
        e.preventDefault();
        this.handleApproveAndNext();
      }
    }
  };

  private readonly handleResetZoom = (): void => {
    this.setState({ zoomTransform: d3.zoomIdentity, activeToepadSlotLabel: null });
  };

  private readonly handleOpenMeasurementsAndScaleModal = (): void => {
    this.setState({ isMeasurementsAndScaleModalOpen: true });
  };

  private readonly handleCloseMeasurementsAndScaleModal = (): void => {
    this.setState({ isMeasurementsAndScaleModalOpen: false });
  };

  private readonly handleToepadPredictorTypeChange = (type: string): void => {
    this.setState({ toepadPredictorType: type });
  };

  render() {
    const { resolved: theme, preference: themePreference, setPreference: setThemePref } = this.context;
    const mainStyles = getMainViewStyles(theme);
    const isToepadView = this.props.selectedViewType === "toepads";
    const currentImage = this.state.images[this.state.currentImageIndex];
    const showToepadGrid =
      isToepadView && this.state.isToepadGridOn && this.state.dataFetched && Boolean(this.state.currentImageURL);
    return (
      <div className={isToepadView ? "toepad-workspace" : undefined} style={isToepadView
        ? { ...mainStyles.container, width: "calc(100vw - 4rem)", height: "calc(100vh - 2rem)", minHeight: 700 }
        : mainStyles.container}>
        {this.state.editRevision !== this.state.exportedRevision && <LandmarkLeaveWarning />}
        {this.state.sessionReady && <SessionInfo onNavigateHome={this.props.onNavigateHome} theme={theme} themePreference={themePreference} onThemeChange={setThemePref} />}
        <Header
          sessionReady={this.state.sessionReady}
          lizardCount={this.state.lizardCount}
          loading={this.state.loading}
          dataFetched={this.state.dataFetched}
          dataError={this.state.dataError}
          selectedViewType={this.props.selectedViewType}
          modelName={this.state.selectedModelName}
          onUpload={this.handleUpload}
          onExportAll={this.handleScatterData}
          onClearHistory={this.handleClearHistory}
          onBackToSelection={() => {
            if (this.props.onNavigateHome) {
              this.props.onNavigateHome();
            } else {
              window.location.href = "/";
            }
          }}
          onOpenMeasurementsModal={this.handleOpenMeasurementsAndScaleModal}
          toepadPredictorType={this.state.toepadPredictorType}
          onToepadPredictorTypeChange={this.handleToepadPredictorTypeChange}
          theme={theme}
        />
        <div style={{ ...mainStyles.mainContentArea, minHeight: 0 }}>
          {" "}
          <HistoryPanel
            showReview={isToepadView}
            uploadHistory={this.state.uploadHistory.filter(
              item => item.viewType === this.props.selectedViewType
            )}
            currentImageIndex={this.state.currentImageIndex}
            uploadProgress={this.state.uploadProgress}
            onSelectImage={this.changeCurrentImage}
            onLoadFromUploads={this.loadImageFromUploads}
            isCollapsed={this.state.isHistoryCollapsed}
            onToggleCollapse={this.handleToggleHistoryCollapse}
            theme={theme}
          />
          <div style={{ ...mainStyles.svgContainer, minWidth: 0 }}>
            {" "}
            <NavigationControls
              currentImageIndex={(() => {
                const filtered = this.state.images.filter((img) => {
                  const historyItem = this.state.uploadHistory.find(h => h.name === img.name);
                  return historyItem?.viewType === this.props.selectedViewType;
                });
                return filtered.findIndex(img => img.name === this.state.imageFilename);
              })()}
              totalImages={this.state.images.filter((img) => {
                const historyItem = this.state.uploadHistory.find(h => h.name === img.name);
                return historyItem?.viewType === this.props.selectedViewType;
              }).length}
              loading={this.state.loading}
              currentReviewStatus={this.state.images[this.state.currentImageIndex]?.reviewStatus}
              onApproveAndNext={isToepadView ? this.handleApproveAndNext : undefined}
              onChangeReviewStatus={isToepadView ? this.handleChangeReviewStatus : undefined}
              onPrevious={() => {
                const filtered = this.state.images.filter((img) => {
                  const historyItem = this.state.uploadHistory.find(h => h.name === img.name);
                  return historyItem?.viewType === this.props.selectedViewType;
                });
                const filteredIdx = filtered.findIndex(img => img.name === this.state.imageFilename);
                if (filteredIdx > 0) {
                  const prevImg = filtered[filteredIdx - 1];
                  const absoluteIdx = this.state.images.findIndex(img => img.name === prevImg.name);
                  this.changeCurrentImage(absoluteIdx);
                }
              }}
              onNext={() => {
                const filtered = this.state.images.filter((img) => {
                  const historyItem = this.state.uploadHistory.find(h => h.name === img.name);
                  return historyItem?.viewType === this.props.selectedViewType;
                });
                const filteredIdx = filtered.findIndex(img => img.name === this.state.imageFilename);
                if (filteredIdx >= 0 && filteredIdx < filtered.length - 1) {
                  const nextImg = filtered[filteredIdx + 1];
                  const absoluteIdx = this.state.images.findIndex(img => img.name === nextImg.name);
                  this.changeCurrentImage(absoluteIdx);
                }
              }}
              theme={theme}
            />
            <ImageVersionControls
              dataFetched={this.state.dataFetched}
              imageSet={this.state.imageSet}
              currentImageURL={this.state.currentImageURL}
              loading={this.state.loading}
              dataLoading={this.state.dataLoading}
              onVersionChange={(imageURL: string) => {
                this.setState({
                  currentImageURL: imageURL,
                });
              }}
              isEditMode={this.state.isEditMode}
              onToggleEditMode={this.handleToggleEditMode}
              onResetZoom={this.handleResetZoom}
              isToepadGridOn={this.state.isToepadGridOn}
              onToggleToepadGrid={isToepadView ? this.handleToggleToepadGrid : undefined}
              theme={theme}
            />
            {this.props.selectedViewType === "free" && (
              <div
                style={{
                  marginTop: 12,
                  border: `1px solid ${theme === "dark" ? "rgba(255,255,255,0.10)" : "rgba(0,0,0,0.10)"}`,
                  borderRadius: 12,
                  overflow: "hidden",
                  background: theme === "dark" ? "rgba(30,42,58,0.85)" : "rgba(255,255,255,0.85)",
                }}
              >
                <button
                  onClick={() =>
                    this.setState((prev) => ({
                      isFreePredictorPanelOpen: !prev.isFreePredictorPanelOpen,
                    }))
                  }
                  style={{
                    width: "100%",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    padding: "10px 12px",
                    background: theme === "dark" ? "rgba(255,255,255,0.02)" : "rgba(0,0,0,0.02)",
                    border: "none",
                    cursor: "pointer",
                    fontWeight: 800,
                    color: theme === "dark" ? "#e0e0e0" : "#111",
                  }}
                  title="Toggle predictor panel"
                >
                  <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span>Predictor</span>
                    <span style={{ fontWeight: 700, fontSize: 12, color: theme === "dark" ? "rgba(255,255,255,0.55)" : "rgba(0,0,0,0.55)" }}>
                      (Free mode)
                    </span>
                  </span>
                  <span style={{ fontSize: 12, color: theme === "dark" ? "rgba(255,255,255,0.65)" : "rgba(0,0,0,0.65)" }}>
                    {this.state.isFreePredictorPanelOpen ? "Hide" : "Show"}
                  </span>
                </button>

                {this.state.isFreePredictorPanelOpen && (
                  <div style={{ padding: "0 0 12px 0" }}>
                    <FreePredictorPanel
                      predictors={this.state.availablePredictors}
                      selectedPredictorId={this.state.freePredictorId}
                      predictorsLoading={this.state.predictorsLoading}
                      error={this.state.predictorsError}
                      hasCurrentImage={Boolean(this.state.imageFilename)}
                      onRefresh={this.refreshPredictors}
                      onSelectPredictorId={(id) => this.setState({ freePredictorId: id })}
                      onUploadPredictor={this.handleUploadFreePredictor}
                      onDeleteSelected={this.handleDeleteSelectedFreePredictor}
                      onAutoplace={this.handleFreeAutoplace}
                      theme={theme}
                    />
                  </div>
                )}
              </div>
            )}
            {isToepadView && currentImage && (
              <CardReader
                key={currentImage.imageSets.original}
                filename={currentImage.sourceName ?? currentImage.name}
                theme={theme}
                result={currentImage.card}
                onResult={card => this.saveCard(currentImage.imageSets, card)}
              />
            )}
            {/* Display extracted ID for toepad view */}
            {this.props.selectedViewType === "toepads" && currentImage?.extractedId && (() => {
              const filenameWithoutExt = this.state.imageFilename?.replace(/\.[^/.]+$/, "") ?? "";
              const idMismatch = currentImage.extractedId !== filenameWithoutExt;

              return (
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  gap: "10px",
                  marginTop: "10px",
                  padding: "8px 16px",
                  backgroundColor: idMismatch ? "#f9a825" : "#2e7d32",
                  borderRadius: "6px",
                  color: idMismatch ? "#333" : "white",
                  fontWeight: "bold",
                }}>
                  <span>🏷️ Specimen ID:</span>
                  <span style={{ fontSize: "18px" }}>{currentImage.extractedId}</span>
                  {currentImage.extractedIdConfidence !== undefined && (
                    <span style={{
                      fontSize: "12px",
                      backgroundColor: "rgba(255,255,255,0.3)",
                      padding: "2px 8px",
                      borderRadius: "4px",
                    }}>
                      {(currentImage.extractedIdConfidence * 100).toFixed(0)}% conf
                    </span>
                  )}
                  {idMismatch && (
                    <button
                      onClick={() => {
                        const newName = `${currentImage.extractedId}.jpg`;
                        if (this.state.uploadHistory.some(item => ExportService.baseName(item.name) === currentImage.extractedId)) {
                          alert("Another specimen already uses this name.");
                          return;
                        }
                        const oldName = this.state.imageFilename;
                        this.setState((prevState) => {
                          const updatedImages = [...prevState.images];
                          const currentIndex = prevState.currentImageIndex;
                          if (currentIndex >= 0 && currentIndex < updatedImages.length) {
                            updatedImages[currentIndex] = {
                              ...updatedImages[currentIndex],
                              sourceName: currentImage.sourceName ?? currentImage.name,
                              name: newName,
                            };
                          }
                          const updatedHistory = prevState.uploadHistory.map(item =>
                            item.name === oldName
                              ? { ...item, name: newName }
                              : item
                          );
                          return {
                            images: updatedImages,
                            uploadHistory: updatedHistory,
                            editRevision: prevState.editRevision + 1,
                            imageFilename: newName,
                          };
                        });
                      }}
                      style={{
                        marginLeft: "auto",
                        padding: "4px 12px",
                        backgroundColor: "#333",
                        color: "white",
                        border: "none",
                        borderRadius: "4px",
                        cursor: "pointer",
                        fontSize: "12px",
                        fontWeight: "bold",
                      }}
                    >
                      Overwrite Name
                    </button>
                  )}
                </div>
              );
            })()}
            {/* Viewer area: Displays SVGViewer, and when toepad grid is active, shows ToepadPanels side-by-side on the right */}
            <div
              style={{
                display: "flex",
                flexDirection: "row",
                alignItems: "flex-start",
                gap: showToepadGrid ? 16 : 0,
                marginTop: showToepadGrid ? 10 : 0,
                flex: 1,
                minHeight: 0,
                overflow: "hidden",
              }}
            >
              {/* Left: Whole lizard image viewer */}
              <div
                style={{
                  flex: showToepadGrid ? "1 1 auto" : "1 1 100%",
                  minWidth: 0,
                  height: "100%",
                  overflow: "auto",
                }}
              >
                <SVGViewer
                  ref={this.svgViewerRef}
                  selectedViewType={this.props.selectedViewType}
                  dataFetched={this.state.dataFetched}
                  loading={this.state.loading}
                  dataLoading={this.state.dataLoading}
                  dataError={this.state.dataError}
                  uploadHistory={this.state.uploadHistory.filter(
                    item => item.viewType === this.props.selectedViewType || !item.viewType
                  )}
                  scatterData={this.state.scatterData}
                  originalScatterData={this.state.originalScatterData}
                  selectedPoint={this.state.selectedPoint}
                  needsScaling={this.state.needsScaling}
                  currentImageURL={this.state.currentImageURL}
                  imageWidth={this.state.imageWidth}
                  imageHeight={this.state.imageHeight}
                  zoomTransform={this.state.zoomTransform}
                  onPointSelect={this.handlePointSelect}
                  onScatterDataUpdate={this.handleScatterDataUpdate}
                  onScalingComplete={this.handleScalingComplete}
                  onZoomChange={this.handleZoomChange}
                  isEditMode={this.state.isEditMode}
                  onToggleEditMode={this.handleToggleEditMode}
                  onResetZoom={this.handleResetZoom}
                  isModalOpen={this.state.isMeasurementsAndScaleModalOpen}
                  boundingBoxes={this.state.currentBoundingBoxes}
                  fitToContainerWidth={this.props.selectedViewType === "toepads"}
                  maxWidth={
                    showToepadGrid
                      ? Math.round(
                          window.innerWidth *
                            (this.state.isHistoryCollapsed ? 0.6 : 0.45)
                        )
                      : undefined
                  }
                  theme={theme}
                />
              </div>

              {/* Right: Side-by-side 2x2 toepad close-up grid */}
              {showToepadGrid && (
                <div
                  style={{
                    flex: "0 0 auto",
                    width: "clamp(400px, min(38vw, 100vh - 535px), 640px)",
                    maxHeight: "100%",
                    overflowY: "auto",
                    paddingRight: 4,
                  }}
                >
                  <ToepadPanels
                    key={currentImage?.imageSets.original}
                    imageURL={this.state.currentImageURL}
                    imageWidth={this.state.imageWidth}
                    imageHeight={this.state.imageHeight}
                    points={this.state.originalScatterData}
                    boundingBoxes={this.state.currentBoundingBoxes}
                    selectedPoint={this.state.selectedPoint}
                    isEditMode={this.state.isEditMode}
                    onToggleEditMode={this.handleToggleEditMode}
                    onPointSelect={this.handlePointSelect}
                    onPointsChange={this.handleToepadPointsChange}
                    onZoomToToe={this.handleZoomToToe}
                    activeSlotLabel={this.state.activeToepadSlotLabel}
                    theme={theme}
                  />
                </div>
              )}
            </div>
          </div>
        </div>
        {this.state.isMeasurementsAndScaleModalOpen && (
          <MeasurementsAndScalePanel
            points={this.state.originalScatterData}
            scaleSettings={this.state.scaleSettings}
            onScaleSettingsChange={this.handleScaleSettingsChange}
            measurements={this.state.measurements}
            onMeasurementsChange={this.handleMeasurementsChange}
            isModal={true}
            onClose={this.handleCloseMeasurementsAndScaleModal}
            viewType={this.props.selectedViewType}
            theme={theme}
          />
        )}
        {this.state.isClearHistoryModalOpen && (
          <div
            style={{
              position: "fixed",
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              backgroundColor: "rgba(0, 0, 0, 0.6)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 1000,
              backdropFilter: "blur(4px)",
            }}
            onClick={this.handleCloseClearHistoryModal}
          >
            <div
              style={{
                backgroundColor: theme === "dark" ? "#1e293b" : "#ffffff",
                color: theme === "dark" ? "#f8fafc" : "#0f172a",
                padding: "28px 32px",
                borderRadius: "16px",
                maxWidth: "440px",
                width: "90%",
                boxShadow: "0 20px 50px rgba(0, 0, 0, 0.3)",
                border: `1px solid ${theme === "dark" ? "#334155" : "#e2e8f0"}`,
                textAlign: "center",
              }}
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ fontSize: "2.5rem", marginBottom: "12px" }}>🗑️</div>
              <h3 style={{ fontSize: "1.4rem", fontWeight: "bold", marginBottom: "8px" }}>
                Clear All History?
              </h3>
              <p
                style={{
                  fontSize: "0.95rem",
                  color: theme === "dark" ? "#94a3b8" : "#64748b",
                  marginBottom: "20px",
                  lineHeight: 1.5,
                }}
              >
                This will delete all uploaded images, processed files, and session data. This action cannot be undone.
              </p>
              <div style={{ display: "flex", gap: "12px", justifyContent: "center" }}>
                <button
                  onClick={this.handleCloseClearHistoryModal}
                  disabled={this.state.loading}
                  style={{
                    backgroundColor: "transparent",
                    color: theme === "dark" ? "#cbd5e1" : "#475569",
                    border: `1px solid ${theme === "dark" ? "#475569" : "#cbd5e1"}`,
                    padding: "10px 20px",
                    borderRadius: "8px",
                    cursor: "pointer",
                    fontWeight: "600",
                  }}
                >
                  Cancel
                </button>
                <button
                  onClick={this.executeClearHistory}
                  disabled={this.state.loading}
                  style={{
                    backgroundColor: "#ef4444",
                    color: "#ffffff",
                    border: "none",
                    padding: "10px 20px",
                    borderRadius: "8px",
                    cursor: "pointer",
                    fontWeight: "600",
                    boxShadow: "0 4px 12px rgba(239, 68, 68, 0.3)",
                  }}
                >
                  {this.state.loading ? "Clearing..." : "Clear History"}
                </button>
              </div>
            </div>
          </div>
        )}
        {this.state.isDeletePredictorModalOpen && (
          <div
            style={{
              position: "fixed",
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              backgroundColor: "rgba(0, 0, 0, 0.6)",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 1000,
              backdropFilter: "blur(4px)",
            }}
            onClick={this.handleCloseDeletePredictorModal}
          >
            <div
              style={{
                backgroundColor: theme === "dark" ? "#1e293b" : "#ffffff",
                color: theme === "dark" ? "#f8fafc" : "#0f172a",
                padding: "28px 32px",
                borderRadius: "16px",
                maxWidth: "440px",
                width: "90%",
                boxShadow: "0 20px 50px rgba(0, 0, 0, 0.3)",
                border: `1px solid ${theme === "dark" ? "#334155" : "#e2e8f0"}`,
                textAlign: "center",
              }}
              onClick={(e) => e.stopPropagation()}
            >
              <div style={{ fontSize: "2.5rem", marginBottom: "12px" }}>🗑️</div>
              <h3 style={{ fontSize: "1.4rem", fontWeight: "bold", marginBottom: "8px" }}>
                Delete Predictor?
              </h3>
              <p
                style={{
                  fontSize: "0.95rem",
                  color: theme === "dark" ? "#94a3b8" : "#64748b",
                  marginBottom: "20px",
                  lineHeight: 1.5,
                }}
              >
                Delete the selected predictor? This action cannot be undone.
              </p>
              <div style={{ display: "flex", gap: "12px", justifyContent: "center" }}>
                <button
                  onClick={this.handleCloseDeletePredictorModal}
                  disabled={this.state.predictorsLoading}
                  style={{
                    backgroundColor: "transparent",
                    color: theme === "dark" ? "#cbd5e1" : "#475569",
                    border: `1px solid ${theme === "dark" ? "#475569" : "#cbd5e1"}`,
                    padding: "10px 20px",
                    borderRadius: "8px",
                    cursor: "pointer",
                    fontWeight: "600",
                  }}
                >
                  Cancel
                </button>
                <button
                  onClick={this.executeDeleteSelectedFreePredictor}
                  disabled={this.state.predictorsLoading}
                  style={{
                    backgroundColor: "#ef4444",
                    color: "#ffffff",
                    border: "none",
                    padding: "10px 20px",
                    borderRadius: "8px",
                    cursor: "pointer",
                    fontWeight: "600",
                    boxShadow: "0 4px 12px rgba(239, 68, 68, 0.3)",
                  }}
                >
                  {this.state.predictorsLoading ? "Deleting..." : "Delete Predictor"}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }
}

export default MainView;

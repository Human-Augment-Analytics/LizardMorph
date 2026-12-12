import { Component, createRef } from "react";
import * as d3 from "d3";
import { getSVGViewerStyles } from "./SVGViewer.style";
import type { ResolvedTheme } from "../contexts/theme";
import type { Point } from "../models/Point";
import type { UploadHistoryItem } from "../models/UploadHistoryItem";
import type { BoundingBox } from "../models/AnnotationsData";

interface SVGViewerProps {
  selectedViewType: string;
  dataFetched: boolean;
  loading: boolean;
  dataLoading: boolean;
  dataError: Error | null;
  uploadHistory: UploadHistoryItem[];
  scatterData: Point[];
  originalScatterData: Point[];
  selectedPoint: Point | null;
  needsScaling: boolean;
  currentImageURL: string | null;
  imageWidth: number;
  imageHeight: number;
  zoomTransform: d3.ZoomTransform;
  onPointSelect: (point: Point | null) => void;
  onScatterDataUpdate: (
    scatterData: Point[],
    originalScatterData: Point[]
  ) => void;
  onScalingComplete: () => void;
  onZoomChange: (transform: d3.ZoomTransform) => void;
  isEditMode: boolean;
  onToggleEditMode: () => void;
  onResetZoom: () => void;
  isModalOpen?: boolean;
  boundingBoxes?: BoundingBox[];
  maxWidth?: number; // Optional max width for constrained views like toepads
  fitToContainerWidth?: boolean; // Scale to fit container width instead of height
  theme: ResolvedTheme;
}

interface SVGViewerState {
  hintDismissed: boolean;
  landmarkSize: number;
  labelSize: number;
  labelColor: string;
  showLabels: boolean;
  showBoundingBoxes: boolean;
  showControls: boolean;
}

interface PositionHistory {
  scatterData: Point[];
  originalScatterData: Point[];
}

export interface ZoomCropTarget {
  x: number;
  y: number;
  size: number;
}

/**
 * Calculates the d3.ZoomTransform needed to focus and center on a crop region (in image coordinates).
 * Scales the crop so it occupies ~75% of the viewport and centers it.
 */
export function computeZoomTransformForCrop(
  crop: ZoomCropTarget,
  imageWidth: number,
  imageHeight: number,
  viewportWidth: number,
  viewportHeight: number
): d3.ZoomTransform {
  if (!imageWidth || !imageHeight || !viewportWidth || !viewportHeight || !crop || !crop.size) {
    return d3.zoomIdentity;
  }

  // Base scale ratio from image space to unzoomed SVG display space
  const scaleRatio = viewportWidth / imageWidth;

  // Size of crop in unzoomed SVG pixels
  const cropSizeSvg = Math.max(crop.size * scaleRatio, 1);

  // Scale factor so the crop occupies ~75% of the viewport's smaller dimension
  const targetK = Math.min(
    Math.max((Math.min(viewportWidth, viewportHeight) * 0.75) / cropSizeSvg, 1.0),
    18.0
  );

  // Center of crop in unzoomed SVG pixels
  const cxSvg = (crop.x + crop.size / 2) * scaleRatio;
  const cySvg = (crop.y + crop.size / 2) * scaleRatio;

  // Translate to center (cxSvg, cySvg) in the viewport
  const tx = viewportWidth / 2 - targetK * cxSvg;
  const ty = viewportHeight / 2 - targetK * cySvg;

  return d3.zoomIdentity.translate(tx, ty).scale(targetK);
}

export class SVGViewer extends Component<SVGViewerProps, SVGViewerState> {
  readonly svgRef = createRef<SVGSVGElement>();
  readonly zoomRef = createRef<d3.ZoomBehavior<SVGSVGElement, unknown>>();
  public renderedWidth = 0;
  public renderedHeight = 0;

  /**
   * Programmatically zoom and center the SVG viewer onto a crop region in image-pixel space.
   */
  public readonly zoomToImageRegion = (
    crop: ZoomCropTarget
  ): d3.ZoomTransform | null => {
    if (!this.svgRef.current || !this.zoomRef.current) return null;
    if (!this.props.imageWidth || !this.props.imageHeight) return null;

    const widthAttr = this.svgRef.current.getAttribute("width");
    const heightAttr = this.svgRef.current.getAttribute("height");
    const width = this.renderedWidth || (widthAttr ? parseFloat(widthAttr) : 0);
    const height = this.renderedHeight || (heightAttr ? parseFloat(heightAttr) : 0);

    if (!width || !height) return null;

    const transform = computeZoomTransformForCrop(
      crop,
      this.props.imageWidth,
      this.props.imageHeight,
      width,
      height
    );

    const svg = d3.select(this.svgRef.current);
    svg.call(this.zoomRef.current.transform, transform);
    this.updateZoomDependentElements(transform.k);
    this.props.onZoomChange(transform);
    return transform;
  };

  /** Current zoom scale factor k, tracked for counter-scaling labels */
  public currentZoomK = 1.0;

  /**
   * Dynamically counter-scales landmark labels and outlines according to the current
   * D3 zoom scale factor k, so the text remains sharp, compact, and never obscures points.
   */
  public readonly updateZoomDependentElements = (k: number): void => {
    const safeK = Math.max(0.1, k || 1.0);
    this.currentZoomK = safeK;
    if (!this.svgRef.current || typeof this.svgRef.current.querySelector !== "function") return;

    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (!scatterPlotGroup.empty()) {
      const effectiveFontSize = this.state.labelSize / safeK;
      const strokeWidth = 1.5 / safeK;
      const textOffset = this.state.landmarkSize + 3 / safeK;

      scatterPlotGroup
        .selectAll<SVGTextElement, Point>("text")
        .attr("font-size", `${effectiveFontSize}px`)
        .attr("stroke-width", `${strokeWidth}px`)
        .attr("x", (d: Point) => d.x + textOffset)
        .attr("y", (d: Point) => d.y - textOffset);
    }

    const bboxGroup = svg.select<SVGGElement>(".bounding-boxes");
    if (!bboxGroup.empty()) {
      bboxGroup
        .selectAll<SVGTextElement, unknown>("text")
        .attr("font-size", `${11 / safeK}px`)
        .attr("stroke-width", `${0.5 / safeK}px`);
      bboxGroup
        .selectAll<SVGGraphicsElement, unknown>("rect, polygon")
        .attr("stroke-width", `${3 / safeK}px`);
    }
  };

  /** Dismiss the edit mode zoom hint badge */
  public readonly dismissHint = (): void => {
    this.setState({ hintDismissed: true });
  };

  /**
   * D3 zoom filter: controls whether wheel (zoom) and mousedown (pan) events are handled.
   * - In View Mode: standard pan & zoom (primary button, non-dblclick)
   * - In Edit Mode: allow zooming (wheel) and panning (drag) when Shift or Alt is pressed
   */
  public readonly zoomFilter = (event: Event): boolean => {
    const mouseEvent = event as MouseEvent;
    if (event.type === "dblclick") {
      event.preventDefault();
      return false;
    }
    if (event.type === "wheel") {
      event.preventDefault();
    }
    // Reject non-primary mouse buttons (e.g. right-click context menu)
    if (mouseEvent.button) {
      return false;
    }
    if (this.props.isEditMode) {
      // In Edit Mode, allow zooming (wheel) and panning (drag) only when Shift or Alt is pressed
      return Boolean(mouseEvent.shiftKey || mouseEvent.altKey);
    }
    // In View Mode, zoom/pan works normally as before without requiring Shift or Alt
    return true;
  };

  constructor(props: SVGViewerProps) {
    super(props);
    this.state = {
      hintDismissed: false,
      landmarkSize: props.selectedViewType === 'toepads' ? 1.0 : 2.0,
      labelSize: props.selectedViewType === 'toepads' ? 8.5 : 9.5,
      labelColor: '#ffffff',
      showLabels: true,
      showBoundingBoxes: false,
      showControls: false
    };
  }
  
  // Performance optimization: Cache scale functions and dimensions
  private cachedScales: {
    scaleXToImg: d3.ScaleLinear<number, number> | null;
    scaleYToImg: d3.ScaleLinear<number, number> | null;
    scaleXDisplay: d3.ScaleLinear<number, number> | null;
    scaleYDisplay: d3.ScaleLinear<number, number> | null;
    svgWidth: number;
    svgHeight: number;
    imageWidth: number;
    imageHeight: number;
  } = {
    scaleXToImg: null,
    scaleYToImg: null,
    scaleXDisplay: null,
    scaleYDisplay: null,
    svgWidth: 0,
    svgHeight: 0,
    imageWidth: 0,
    imageHeight: 0,
  };

  private sizeObserver?: ResizeObserver;

  componentDidMount() {
    const container = this.svgRef.current?.parentElement;
    if (container && this.props.fitToContainerWidth && typeof ResizeObserver !== "undefined") {
      let previousWidth = container.clientWidth;
      this.sizeObserver = new ResizeObserver(() => {
        if (container.clientWidth === previousWidth) return;
        previousWidth = container.clientWidth;
        this.props.onResetZoom?.();
        this.renderSVG();
      });
      this.sizeObserver.observe(container);
    }
    // Add keyboard event listener
    window.addEventListener('keydown', this.handleKeyDown);
  }

  componentWillUnmount() {
    this.sizeObserver?.disconnect();
    // Remove keyboard event listener
    window.removeEventListener('keydown', this.handleKeyDown);
  }

  componentDidUpdate(prevProps: SVGViewerProps) {
    // If image URL cleared to null/empty (e.g. on clear history), wipe SVG DOM completely
    if (!this.props.currentImageURL && this.svgRef.current) {
      const svg = d3.select(this.svgRef.current);
      svg.selectAll("*").remove();
      return;
    }

    // Handle image URL changes without full re-render to preserve zoom
    if (prevProps.currentImageURL !== this.props.currentImageURL && 
        this.props.currentImageURL && 
        this.svgRef.current) {
      this.resetHistory();
      this.updateImageSource();
      return;
    }

    if (
      this.props.currentImageURL &&
      this.props.imageWidth &&
      this.props.imageHeight &&
      (prevProps.imageWidth !== this.props.imageWidth ||
        prevProps.imageHeight !== this.props.imageHeight ||
        prevProps.maxWidth !== this.props.maxWidth ||
        this.props.needsScaling ||
        prevProps.boundingBoxes !== this.props.boundingBoxes ||
        (this.props.boundingBoxes && this.props.boundingBoxes.length !== (prevProps.boundingBoxes?.length || 0)) ||
        prevProps.originalScatterData.length !== this.props.originalScatterData.length)
    ) {
      setTimeout(() => {
        this.renderSVG();
      }, 0);
    }

    // Update drag behavior if edit mode changed
    if (prevProps.isEditMode !== this.props.isEditMode) {
      this.updateDragBehavior();

      // Reset history when edit mode starts on a new image
      if (this.props.isEditMode && this.currentImageId !== this.props.currentImageURL) {
        this.resetHistory();
      }

      // Re-sync d3 zoom internal transform when switching edit/view modes to prevent transform jumping
      if (this.svgRef.current && this.zoomRef.current) {
        const currentTransform = d3.zoomTransform(this.svgRef.current);
        if (
          currentTransform.k !== this.props.zoomTransform.k ||
          currentTransform.x !== this.props.zoomTransform.x ||
          currentTransform.y !== this.props.zoomTransform.y
        ) {
          const svg = d3.select(this.svgRef.current);
          svg.call(this.zoomRef.current.transform, this.props.zoomTransform);
        }
      }
    }

    // Landmarks moved outside this viewer (e.g. the toepad close-ups): record undo and sync positions
    if (
      prevProps.originalScatterData !== this.props.originalScatterData &&
      this.props.originalScatterData !== this.lastEmittedOriginal &&
      prevProps.originalScatterData.length === this.props.originalScatterData.length &&
      prevProps.originalScatterData.length > 0 &&
      !this.props.needsScaling &&
      !prevProps.needsScaling &&
      !this.isDragging
    ) {
      this.pushHistory({
        scatterData: prevProps.scatterData,
        originalScatterData: prevProps.originalScatterData,
      });
      const display = this.syncPositionsFromOriginal();
      if (display) {
        this.emitScatterDataUpdate(display, this.props.originalScatterData);
      }
    }

    if (prevProps.selectedPoint !== this.props.selectedPoint) {
      this.updatePointSelection();
    }

    // Re-sync zoom dependent elements when zoom transform prop changes
    if (this.props.zoomTransform?.k && this.props.zoomTransform.k !== this.currentZoomK) {
      this.updateZoomDependentElements(this.props.zoomTransform.k);
    }

    // Apply zoom transform if it changed in either mode
    if (
      prevProps.zoomTransform !== this.props.zoomTransform &&
      this.svgRef.current &&
      this.zoomRef.current
    ) {
      const currentTransform = d3.zoomTransform(this.svgRef.current);
      if (
        currentTransform.k !== this.props.zoomTransform.k ||
        currentTransform.x !== this.props.zoomTransform.x ||
        currentTransform.y !== this.props.zoomTransform.y
      ) {
        const svg = d3.select(this.svgRef.current);
        svg.call(this.zoomRef.current.transform, this.props.zoomTransform);
      }
    }
  }

  // Handle right-click to toggle edit mode
  private handleContextMenu = (event: React.MouseEvent): void => {
    event.preventDefault(); // Prevent default context menu
    this.props.onToggleEditMode();
  };

  // Update only the image source without re-rendering the entire SVG
  private updateImageSource = (): void => {
    if (!this.svgRef.current) return;
    
    const svg = d3.select(this.svgRef.current);
    const imageElement = svg.select(".background-img");
    
    if (!imageElement.empty()) {
      // Set both src (for HTML img) and href (fallback for SVG image)
      imageElement.attr("src", this.props.currentImageURL);
      imageElement.attr("href", this.props.currentImageURL);
      imageElement.attr("xlink:href", this.props.currentImageURL);
    }
    
    // D3 keeps its transform on the SVG across scans. Reset it to identity
    // for a new specimen so the next drag uses the visible coordinates.
    if (this.props.zoomTransform) {
      if (this.zoomRef.current) {
        svg.call(this.zoomRef.current.transform, this.props.zoomTransform);
      } else {
        const zoomContainer = svg.select(".zoom-container");
        if (!zoomContainer.empty()) {
          const transformString = this.props.zoomTransform.toString();
          zoomContainer.attr("transform", transformString);
        }
      }
    }
  };

  private readonly renderSVG = (): void => {
    if (
      this.props.currentImageURL &&
      this.props.imageWidth &&
      this.props.imageHeight
    ) {
      console.log(
        "Rendering SVG with image dimensions:",
        this.props.imageWidth,
        "x",
        this.props.imageHeight
      );

      const svg = d3.select<SVGSVGElement, unknown>(this.svgRef.current!);
      svg.selectAll("*").remove(); // Clear SVG first to prevent duplication

      // Add drop shadow filter for label readability (no stroke outline needed)
      const defs = svg.append("defs");
      const filter = defs.append("filter")
        .attr("id", "label-shadow")
        .attr("x", "-20%").attr("y", "-20%")
        .attr("width", "140%").attr("height", "140%");
      filter.append("feDropShadow")
        .attr("dx", "0").attr("dy", "0")
        .attr("stdDeviation", "1.5")
        .attr("flood-color", "black")
        .attr("flood-opacity", "0.9");

      // Calculate dimensions maintaining aspect ratio
      let width: number;
      let height: number;

      if (this.props.fitToContainerWidth) {
        // The history rail and grid can resize independently of the viewport.
        let containerWidth = this.svgRef.current?.parentElement?.clientWidth || window.innerWidth * 0.65;
        if (this.props.maxWidth && containerWidth > this.props.maxWidth) {
          containerWidth = this.props.maxWidth;
        }
        width = containerWidth;
        height = width * (this.props.imageHeight / this.props.imageWidth);

        // Cap height to window height if too tall
        const maxHeight = window.innerHeight * 0.7;
        if (height > maxHeight) {
          height = maxHeight;
          width = height * (this.props.imageWidth / this.props.imageHeight);
        }
      } else {
      // Default: scale based on window height
        const windowHeight = window.innerHeight - window.innerHeight * 0.2;
        width = windowHeight * (this.props.imageWidth / this.props.imageHeight);
        height = windowHeight;

        // If maxWidth is provided, constrain to it
        if (this.props.maxWidth && width > this.props.maxWidth) {
          width = this.props.maxWidth;
          height = width * (this.props.imageHeight / this.props.imageWidth);
        }
      }

      svg.attr("width", width).attr("height", height);
      this.renderedWidth = width;
      this.renderedHeight = height;

      // Calculate scaling factors
      const xScale = width / this.props.imageWidth;
      const yScale = height / this.props.imageHeight;

      console.log("Scaling factors:", xScale, yScale);

      // Define scaling functions
      if (this.props.needsScaling) {
        console.log("Scaling scatter data to match SVG dimensions");

        // Only calculate scale once per image load
        const scaleX = d3
          .scaleLinear()
          .domain([0, this.props.imageWidth])
          .range([0, width]);

        const scaleY = d3
          .scaleLinear()
          .domain([0, this.props.imageHeight])
          .range([0, height]); // Scale the data
        const scaledData = this.props.originalScatterData.map(
          (point: Point) => {
            if (typeof point.x === "number" && typeof point.y === "number") {
              return {
                ...point,
                x: scaleX(point.x),
                y: scaleY(point.y),
              };
            } else {
              console.error("Invalid point data:", point);
              return { ...point, x: 0, y: 0 };
            }
          }
        );

        if (scaledData.length > 0) {
          console.log(
            "First original point:",
            this.props.originalScatterData[0]
          );
          console.log("First scaled data point:", scaledData[0]);
        }

        // Update parent component with scaled data
        this.emitScatterDataUpdate(
          scaledData,
          this.props.originalScatterData
        );
        this.props.onScalingComplete();
      }

      // Create container for zoom behavior
      const zoomContainer = svg.append("g").attr("class", "zoom-container");

      // Add image to the zoom container
      // Add image to the zoom container using foreignObject to bypass SVG-specific rendering bugs and security sandboxes
      zoomContainer
        .append("foreignObject")
        .attr("x", 0)
        .attr("y", 0)
        .attr("width", width)
        .attr("height", height)
        .append("xhtml:img")
        .attr("class", "background-img")
        .attr("src", this.props.currentImageURL)
        .style("width", "100%")
        .style("height", "100%")
        .style("object-fit", "fill")
        .style("pointer-events", "none")
        .attr("draggable", "false");

      // Add bounding boxes to the zoom container (if available and visible)
      if (this.state.showBoundingBoxes && this.props.boundingBoxes && this.props.boundingBoxes.length > 0) {
        const bboxGroup = zoomContainer
          .append("g")
          .attr("class", "bounding-boxes");
        
        // Scale functions for bounding boxes
        const scaleX = d3.scaleLinear()
          .domain([0, this.props.imageWidth])
          .range([0, width]);
        const scaleY = d3.scaleLinear()
          .domain([0, this.props.imageHeight])
          .range([0, height]);
        
        // Color scheme based on class label
        const labelColors: Record<string, string> = {
          'bot_finger': '#00ff00', 'up_finger': '#00cc00', 'finger': '#00ff00', 'toe/finger': '#00ff00',
          'bot_toe': '#0088ff', 'up_toe': '#0066dd', 'toe': '#0088ff',
          'ruler': '#ff8800', 'scale': '#ff8800',
          'id': '#cc44ff',
        };
        const defaultColor = '#ffffff';
        
        this.props.boundingBoxes.forEach((bbox, index) => {
          const scaledX = scaleX(bbox.left);
          const scaledY = scaleY(bbox.top);
          const scaledWidth = scaleX(bbox.width);
          const scaledHeight = scaleY(bbox.height);
          
          const label = (bbox.label || '').toLowerCase();
          const color = labelColors[label] || defaultColor;
          
          // Calculate coverage for logging
          const boxArea = bbox.width * bbox.height;
          const imageArea = this.props.imageWidth * this.props.imageHeight;
          const coverageRatio = boxArea / imageArea;
          
          console.log(`Rendering bounding box ${index}:`, {
            original: { left: bbox.left, top: bbox.top, width: bbox.width, height: bbox.height },
            scaled: { x: scaledX, y: scaledY, width: scaledWidth, height: scaledHeight },
            coverage: `${(coverageRatio * 100).toFixed(1)}%`,
            label: bbox.label || 'unknown'
          });
          
          if (bbox.obb_corners && bbox.obb_corners.length === 4) {
            // Draw rotated bounding box via polygon
            const pointsString = bbox.obb_corners.map(p => `${scaleX(p.x)},${scaleY(p.y)}`).join(" ");
            bboxGroup
              .append("polygon")
              .attr("points", pointsString)
              .attr("fill", "none")
              .attr("stroke", color)
              .attr("stroke-width", 3)
              .attr("stroke-dasharray", "8,4")
              .attr("opacity", 0.9)
              .style("pointer-events", "none");
            
            // Add label text near the first corner of the OBB
            if (bbox.label) {
              const firstCorner = bbox.obb_corners[0];
              bboxGroup
                .append("text")
                .attr("x", scaleX(firstCorner.x))
                .attr("y", scaleY(firstCorner.y) - 4)
                .text(bbox.label)
                .attr("fill", color)
                .attr("font-size", "11px")
                .attr("font-weight", "bold")
                .attr("stroke", "black")
                .attr("stroke-width", "0.5px")
                .style("pointer-events", "none");
            }
          } else {
            // Draw axis-aligned bounding box
            bboxGroup
              .append("rect")
              .attr("x", scaledX)
              .attr("y", scaledY)
              .attr("width", scaledWidth)
              .attr("height", scaledHeight)
              .attr("fill", "none")
              .attr("stroke", color)
              .attr("stroke-width", 3)
              .attr("stroke-dasharray", "8,4")
              .attr("opacity", 0.9)
              .style("pointer-events", "none");
            
            // Add label text above the box
            if (bbox.label) {
              bboxGroup
                .append("text")
                .attr("x", scaledX)
                .attr("y", scaledY - 4)
                .text(bbox.label)
                .attr("fill", color)
                .attr("font-size", "11px")
                .attr("font-weight", "bold")
                .attr("stroke", "black")
                .attr("stroke-width", "0.5px")
                .style("pointer-events", "none");
            }
          }
        });
      }

      // Add scatter points to the zoom container
      const scatterPlotGroup = zoomContainer
        .append("g")
        .attr("class", "scatter-points");

      // Always scale from originalScatterData to match current SVG dimensions
      // (this ensures correct scaling when maxWidth constraint is applied)
      const scaleXForPoints = d3.scaleLinear()
        .domain([0, this.props.imageWidth])
        .range([0, width]);
      const scaleYForPoints = d3.scaleLinear()
        .domain([0, this.props.imageHeight])
        .range([0, height]);

      const scaledPointsForRender = this.props.originalScatterData.map((point: Point) => ({
        ...point,
        x: scaleXForPoints(point.x),
        y: scaleYForPoints(point.y),
      }));

      const pointGroups = scatterPlotGroup
        .selectAll("g")
        .data(scaledPointsForRender)
        .enter()
        .append("g")
        .attr("data-landmark-id", (d: Point) => d.id) // Add unique identifier to each group
        .attr("class", "landmark-group");

      pointGroups.each((d, i, nodes) => {
        const g = d3.select(nodes[i]);

        // Add the point
        const size = this.state.landmarkSize;
        // const fontSize = Math.max(6, size * 2);
        // const textOffset = size + 1;
        
        g.append("circle")
          .attr("cx", d.x)
          .attr("cy", d.y)
          .attr("r", size)
          .attr(
            "fill",
            this.isOutlineMode ? "transparent" : (
              this.props.selectedPoint && d.id === this.props.selectedPoint.id
                ? "yellow"
                : "red"
            )
          )
          .attr("stroke", this.isOutlineMode ? (
            this.props.selectedPoint && d.id === this.props.selectedPoint.id
              ? "yellow"
              : "red"
          ) : "none")
          .attr("stroke-width", this.isOutlineMode ? "0.5" : "0")
          .attr("data-id", d.id)
          .attr("opacity", this.isTransparentMode ? 0.3 : 1.0)
          .style("cursor", "pointer")
          .style("pointer-events", "all");

        // Add the number label
        if (this.state.showLabels) {
          const k = Math.max(0.1, this.currentZoomK || this.props.zoomTransform?.k || 1.0);
          const effectiveFontSize = this.state.labelSize / k;
          const strokeWidth = 1.5 / k;
          const textOffset = size + 3 / k;

          g.append("text")
            .attr("x", d.x + textOffset)
            .attr("y", d.y - textOffset)
            .text(d.id + 1)
            .attr("font-size", `${effectiveFontSize}px`)
            .attr("font-weight", "700")
            .attr("font-family", "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif")
            .attr("fill", this.state.labelColor)
            .attr("stroke", "rgba(0, 0, 0, 0.85)")
            .attr("stroke-width", `${strokeWidth}px`)
            .attr("paint-order", "stroke fill")
            .attr("filter", "url(#label-shadow)")
            .attr("opacity", this.isTransparentMode ? 0.6 : 1.0)
            .style("pointer-events", "none")
            .style("user-select", "none");

          g.append("title")
            .text(`Landmark ${d.id + 1}${typeof d.box_idx === "number" ? ` (Toe #${d.box_idx + 1})` : ""}`);
        }
      });

      // Set data-landmark-id on the groups for proper drag selection
      pointGroups.attr("data-landmark-id", (d: Point) => d.id);

      // Add drag behavior only if in edit mode
      if (this.props.isEditMode) {
        pointGroups.call(
          d3
            .drag<SVGGElement, Point>()
            .filter((event: Event) => {
              const mouseEvent = event as MouseEvent;
              if (mouseEvent.shiftKey || mouseEvent.altKey) {
                return false;
              }
              return !mouseEvent.button;
            })
            .on("start", this.dragstarted)
            .on("drag", this.dragged)
            .on("end", this.dragended)
        );
      }

      // Add zoom behavior, preserving the current zoom state
      const zoom = d3
        .zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.5, 20])
        .wheelDelta((event) => {
          // Smooth, controlled zoom step
          return -event.deltaY * (event.deltaMode === 1 ? 0.015 : event.deltaMode ? 0.25 : 0.00075);
        })
        .on("zoom", (event) => {
          zoomContainer.attr("transform", event.transform.toString());
          this.updateZoomDependentElements(event.transform.k);
          this.props.onZoomChange(event.transform);
        })
        .filter(this.zoomFilter);

      // Store the zoom reference for external control
      this.zoomRef.current = zoom;

      // Always attach zoom
      svg.call(zoom);

      // Always apply the stored transform to preserve zoom state in both modes
      if (
        this.props.zoomTransform &&
        this.props.zoomTransform !== d3.zoomIdentity
      ) {
        svg.call(zoom.transform, this.props.zoomTransform);
      }

      // Click-to-place: in free mode + edit mode, clicking the background adds a new landmark
      if (this.props.selectedViewType === "free") {
        svg.on("click.place", (event: MouseEvent) => {
          if (!this.props.isEditMode) return;
          // Do not place landmarks if Shift or Alt is held (used for zoom/pan)
          if (event.shiftKey || event.altKey) return;
          // Ignore clicks on existing landmarks (circles/text)
          const target = event.target as Element;
          if (target.tagName === "circle" || target.tagName === "text") return;
          // Also ignore if the click is on a landmark group child
          const parentTag = target.parentElement?.tagName;
          if (parentTag === "g" && target.parentElement?.classList.contains("landmark-group")) return;

          this.updateCachedScales();
          if (!this.cachedScales.scaleXToImg || !this.cachedScales.scaleYToImg) return;

          // Get click position in SVG coordinates, accounting for zoom transform
          const pt = d3.pointer(event, this.svgRef.current!);
          const transform = d3.zoomTransform(this.svgRef.current!);
          const svgX = (pt[0] - transform.x) / transform.k;
          const svgY = (pt[1] - transform.y) / transform.k;

          // Convert to image coordinates
          const imgX = this.cachedScales.scaleXToImg(svgX);
          const imgY = this.cachedScales.scaleYToImg(svgY);

          // Generate next sequential ID
          const maxId = this.props.originalScatterData.length > 0
            ? Math.max(...this.props.originalScatterData.map(p => p.id))
            : -1;
          const newId = maxId + 1;

          // Save history for undo
          this.saveToHistory();

          // Create new point in image space
          const newOriginalPoint: Point = { id: newId, x: imgX, y: imgY };

          // Create display-space version
          const newDisplayPoint: Point = {
            id: newId,
            x: this.cachedScales.scaleXDisplay ? this.cachedScales.scaleXDisplay(imgX) : svgX,
            y: this.cachedScales.scaleYDisplay ? this.cachedScales.scaleYDisplay(imgY) : svgY,
          };

          // Update data arrays
          const updatedOriginal = [...this.props.originalScatterData, newOriginalPoint];
          const updatedDisplay = [...this.props.scatterData, newDisplayPoint];

          // Propagate to parent — componentDidUpdate detects length change and re-renders
          this.emitScatterDataUpdate(updatedDisplay, updatedOriginal);
        });
      }
    }
  };

  private readonly updatePointSelection = (): void => {
    if (this.svgRef.current && this.props.scatterData.length > 0) {
      const svg = d3.select(this.svgRef.current);
      svg
        .selectAll<SVGCircleElement, Point>("circle")
        .attr("fill", (d: Point) => {
          if (this.isOutlineMode) {
            return "transparent";
          }
          return this.props.selectedPoint && d.id === this.props.selectedPoint.id
            ? "yellow"
            : "red";
        })
        .attr("stroke", (d: Point) => {
          if (this.isOutlineMode) {
            return this.props.selectedPoint && d.id === this.props.selectedPoint.id
              ? "yellow"
              : "red";
          }
          return "none";
        })
        .attr("stroke-width", this.isOutlineMode ? "0.5" : "0")
        .attr("opacity", this.isTransparentMode ? 0.3 : 1.0);
      
      // Update text opacity as well
      svg
        .selectAll<SVGTextElement, Point>("text")
        .attr("opacity", this.isTransparentMode ? 0.6 : 1.0);
    }
  };

  public readonly dragstarted = (
    event: d3.D3DragEvent<SVGGElement, Point, Point>,
    d: Point
  ): void => {
    // When Shift or Alt is pressed, do NOT initiate landmark dragging so the event passes through to panning the canvas
    if (event.sourceEvent?.shiftKey || event.sourceEvent?.altKey) {
      return;
    }

    event.sourceEvent.stopPropagation();
    
    // Only allow drag if this landmark is already selected (yellow) or if no landmark is currently selected
    const isCurrentlySelected = this.props.selectedPoint && this.props.selectedPoint.id === d.id;
    const noLandmarkSelected = !this.props.selectedPoint;
    
    if (!isCurrentlySelected && !noLandmarkSelected) {
      // If clicking on a non-selected landmark while another is selected, just select it without starting drag
      this.handlePointClick(d);
      
      // Update visual selection
      const svg = d3.select(this.svgRef.current);
      const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
      scatterPlotGroup.selectAll<SVGGElement, Point>("g").each((pointData, i, nodes) => {
        const group = d3.select(nodes[i]);
        const circle = group.select("circle");
        if (pointData.id === d.id) {
          // Preserve outline mode when updating selection
          if (this.isOutlineMode) {
            circle.attr("fill", "transparent").attr("stroke", "yellow");
          } else {
            circle.attr("fill", "yellow").attr("stroke", "none");
          }
        } else {
          // Preserve outline mode when updating selection
          if (this.isOutlineMode) {
            circle.attr("fill", "transparent").attr("stroke", "red");
          } else {
            circle.attr("fill", "red").attr("stroke", "none");
          }
        }
      });
      return; // Don't start dragging
    }
    
    // Save current state to history before starting drag
    this.saveToHistory();
    
    // Store the starting position to distinguish between clicks and drags
    const point = d3.pointer(event, this.svgRef.current);
    this.dragStartPosition = { x: point[0], y: point[1] };
    
    this.isDragging = true;
    this.draggedLandmarkId = d.id; // Store the landmark ID being dragged
    
    // Use the data directly from the drag event instead of DOM traversal
    const clickedData = d;
    
    // Find the group element for this landmark
    const clickedGroup = d3.select(event.sourceEvent.target.parentNode as Element);
    // Raise for z-order only — do not set stroke on <g>; it inherits to <text> and outlines the numbers
    clickedGroup.raise();
    this.handlePointClick(clickedData);
    
    // Update visual selection by finding the correct group and updating its circle
    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    scatterPlotGroup.selectAll<SVGGElement, Point>("g").each((pointData, i, nodes) => {
      const group = d3.select(nodes[i]);
      const circle = group.select("circle");
      if (pointData.id === clickedData.id) {
        // Preserve outline mode when updating selection
        if (this.isOutlineMode) {
          circle.attr("fill", "transparent").attr("stroke", "yellow");
        } else {
          circle.attr("fill", "yellow").attr("stroke", "none");
        }
      } else {
        // Preserve outline mode when updating selection
        if (this.isOutlineMode) {
          circle.attr("fill", "transparent").attr("stroke", "red");
        } else {
          circle.attr("fill", "red").attr("stroke", "none");
        }
      }
    });
  };

  private readonly dragged = (
    event: d3.D3DragEvent<SVGGElement, Point, Point>
  ): void => {
    // Only allow dragging if we're actually dragging (isDragging is true)
    if (!this.isDragging || this.draggedLandmarkId === null || !this.dragStartPosition) return;
    
    // Check if we've moved enough to consider this a drag (not just a click)
    const currentPoint = d3.pointer(event, this.svgRef.current);
    const distance = Math.sqrt(
      Math.pow(currentPoint[0] - this.dragStartPosition.x, 2) + 
      Math.pow(currentPoint[1] - this.dragStartPosition.y, 2)
    );
    
    if (distance < this.CLICK_THRESHOLD) {
      // Haven't moved enough to consider this a drag, just a click
      return;
    }
    
    // Performance optimization: Update cached scales if needed
    this.updateCachedScales();
    
    // Use the stored landmark ID to ensure we're dragging the correct landmark
    const clickedData = this.getLandmarkData(this.draggedLandmarkId);
    if (!clickedData) return;
    
    // Find the group element for this landmark
    const clickedGroup = d3.select(this.svgRef.current)
      .select(`g[data-landmark-id="${this.draggedLandmarkId}"]`);
    
    const point = d3.pointer(event, this.svgRef.current);
    const transform = d3.zoomTransform(this.svgRef.current!);

    // SVG/display coordinates
    const x = (point[0] - transform.x) / transform.k;
    const y = (point[1] - transform.y) / transform.k;

    // Use cached scale functions for better performance
    if (this.cachedScales.scaleXToImg && this.cachedScales.scaleYToImg) {
      const newImgX = this.cachedScales.scaleXToImg(x);
      const newImgY = this.cachedScales.scaleYToImg(y);

      // Performance optimization: Only update the visual position immediately
      // Don't update parent component on every drag event
      const currentK = Math.max(0.1, transform.k || this.currentZoomK || 1.0);
      const textOffset = this.state.landmarkSize + 3 / currentK;
      clickedGroup.select("circle").attr("cx", x).attr("cy", y);
      clickedGroup.select("text").attr("x", x + textOffset).attr("y", y - textOffset);

      // Keep D3's bound positions current for the next zoom, then commit
      // image-space coordinates once on release, even for a single fast move.
      clickedGroup.datum({ ...clickedData, x, y });
      this.pendingMove = { id: clickedData.id, x: newImgX, y: newImgY };
    }
  };

  public readonly dragended = (
    event: d3.D3DragEvent<SVGGElement, Point, Point>
  ): void => {
    if (!this.isDragging) {
      return;
    }
    event.sourceEvent.stopPropagation();
    // Clear any inherited stroke on the group (legacy drags used stroke here and outlined labels)
    d3.select(event.sourceEvent.target.parentNode as Element).attr("stroke", "none");
    
    // Reset drag state
    this.isDragging = false;
    this.draggedLandmarkId = null;
    this.dragStartPosition = null;
    
    const move = this.pendingMove;
    this.pendingMove = null;
    if (move && this.cachedScales.scaleXDisplay && this.cachedScales.scaleYDisplay) {
      const { scaleXDisplay, scaleYDisplay } = this.cachedScales;
      const points = this.props.originalScatterData.map(point =>
        point.id === move.id ? { ...point, ...move } : point
      );
      const display = points.map(point => ({
        ...point, x: scaleXDisplay(point.x), y: scaleYDisplay(point.y),
      }));
      this.updateSVGPositions(display);
      this.emitScatterDataUpdate(display, points);
    }
  };

  // Add or remove drag behavior on points depending on edit mode
  private readonly updateDragBehavior = (): void => {
    if (!this.svgRef.current) return;
    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (scatterPlotGroup.empty()) return;
    const pointGroups = scatterPlotGroup.selectAll<SVGGElement, Point>("g");
    if (this.props.isEditMode) {
      pointGroups.call(
        d3
          .drag<SVGGElement, Point>()
          .filter((event: Event) => {
            const mouseEvent = event as MouseEvent;
            if (mouseEvent.shiftKey || mouseEvent.altKey) {
              return false;
            }
            return !mouseEvent.button;
          })
          .on("start", this.dragstarted)
          .on("drag", this.dragged)
          .on("end", this.dragended)
      );
    } else {
      pointGroups.call(
        d3
          .drag<SVGGElement, Point>()
          .on("start", null)
          .on("drag", null)
          .on("end", null)
      );

      this.props.onPointSelect(null);
    }
  };

  private pendingMove: Point | null = null;
  private isDragging = false;
  private draggedLandmarkId: number | null = null; // Track which landmark is being dragged
  private dragStartPosition: { x: number; y: number } | null = null; // Track drag start position
  private readonly CLICK_THRESHOLD = 5; // Minimum pixel movement to consider as dragging

  // Transparency mode for landmarks
  private isTransparentMode = false;
  
  // Outline mode for landmarks
  private isOutlineMode = false;

  // Undo functionality - per image history
  private positionHistory: PositionHistory[] = [];
  private currentImageId: string | null = null;
  private readonly MAX_HISTORY_SIZE = 10;

  // Last originalScatterData this viewer sent to the parent, so its own edits aren't mistaken for external ones
  private lastEmittedOriginal: Point[] | null = null;

  private emitScatterDataUpdate = (scatterData: Point[], originalScatterData: Point[]): void => {
    this.lastEmittedOriginal = originalScatterData;
    this.props.onScatterDataUpdate(scatterData, originalScatterData);
  };

  private pushHistory = (state: PositionHistory): void => {
    this.positionHistory.push(state);

    // Limit history size
    if (this.positionHistory.length > this.MAX_HISTORY_SIZE) {
      this.positionHistory.shift();
    }
  };

  // Save current position state to history
  private saveToHistory = (): void => {
    this.pushHistory({
      scatterData: [...this.props.scatterData],
      originalScatterData: [...this.props.originalScatterData]
    });
  };

  // Undo last position change
  private undoLastChange = (): void => {
    console.log("Attempting undo, history length:", this.positionHistory.length);
    if (this.positionHistory.length === 0) {
      return;
    }

    const lastState = this.positionHistory.pop();
    if (lastState) {
      const pointCountChanged = lastState.originalScatterData.length !== this.props.originalScatterData.length;
      // Grid and history toggles can change the viewport after the snapshot.
      const display = pointCountChanged ? null : this.syncPositionsFromOriginal(lastState.originalScatterData);
      this.emitScatterDataUpdate(display ?? lastState.scatterData, lastState.originalScatterData);
    }
  };

  // Update SVG element positions directly
  private updateSVGPositions = (scatterData: Point[]): void => {
    if (!this.svgRef.current) return;
    
    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (scatterPlotGroup.empty()) return;
    
    scatterPlotGroup.selectAll<SVGGElement, Point>("g.landmark-group")
      .data(scatterData, (d: Point) => d.id);
    // Update circle positions
    scatterPlotGroup.selectAll<SVGCircleElement, Point>("circle")
      .data(scatterData, (d: Point) => d.id)
      .attr("cx", (d: Point) => d.x)
      .attr("cy", (d: Point) => d.y);
    
    // Update text positions
    const k = Math.max(0.1, this.currentZoomK || 1.0);
    const textOffset = this.state.landmarkSize + 3 / k;
    scatterPlotGroup.selectAll<SVGTextElement, Point>("text")
      .data(scatterData, (d: Point) => d.id)
      .attr("x", (d: Point) => d.x + textOffset)
      .attr("y", (d: Point) => d.y - textOffset);
  };

  // Move rendered landmarks to match originalScatterData; returns the display-space points
  private syncPositionsFromOriginal = (original = this.props.originalScatterData): Point[] | null => {
    if (!this.svgRef.current) return null;
    const svg = d3.select(this.svgRef.current);
    if (!+svg.attr("width") || !+svg.attr("height")) return null;

    this.updateCachedScales();
    const { scaleXDisplay, scaleYDisplay } = this.cachedScales;
    if (!scaleXDisplay || !scaleYDisplay) return null;

    const display = original.map((p: Point) => ({
      ...p,
      x: scaleXDisplay(p.x),
      y: scaleYDisplay(p.y),
    }));
    const k = Math.max(0.1, this.currentZoomK || 1.0);
    const textOffset = this.state.landmarkSize + 3 / k;

    svg
      .select<SVGGElement>(".scatter-points")
      .selectAll<SVGGElement, Point>("g.landmark-group")
      .data(display, (d: Point) => d.id)
      .each((d, i, nodes) => {
        const g = d3.select(nodes[i]);
        g.select("circle").attr("cx", d.x).attr("cy", d.y);
        g.select("text").attr("x", d.x + textOffset).attr("y", d.y - textOffset);
      });

    return display;
  };

  // Update landmark sizes
  private updateLandmarkSizes = (): void => {
    if (!this.svgRef.current) return;

    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (scatterPlotGroup.empty()) return;

    const k = Math.max(0.1, this.currentZoomK || 1.0);
    const size = this.state.landmarkSize;
    const textOffset = size + 3 / k;
    const effectiveFontSize = this.state.labelSize / k;
    const strokeWidth = 1.5 / k;

    // Update circle sizes
    scatterPlotGroup.selectAll<SVGCircleElement, Point>("circle")
      .attr("r", size);

    // Update text sizes, positions, and color with counter-scaling and dark outline
    scatterPlotGroup.selectAll<SVGTextElement, Point>("text")
      .attr("font-size", `${effectiveFontSize}px`)
      .attr("stroke-width", `${strokeWidth}px`)
      .attr("stroke", "rgba(0, 0, 0, 0.85)")
      .attr("paint-order", "stroke fill")
      .attr("font-weight", "700")
      .attr("fill", this.state.labelColor)
      .attr("x", (d: Point) => d.x + textOffset)
      .attr("y", (d: Point) => d.y - textOffset);
  };

  // Handle landmark size change
  private handleLandmarkSizeChange = (event: React.ChangeEvent<HTMLInputElement>): void => {
    const newSize = parseFloat(event.target.value);
    this.setState({ landmarkSize: newSize }, () => {
      this.updateLandmarkSizes();
    });
  };

  // Handle label size change
  private handleLabelSizeChange = (event: React.ChangeEvent<HTMLInputElement>): void => {
    const newSize = parseFloat(event.target.value);
    this.setState({ labelSize: newSize }, () => {
      this.updateLandmarkSizes();
    });
  };

  // Handle label color change
  private handleLabelColorChange = (event: React.ChangeEvent<HTMLInputElement>): void => {
    this.setState({ labelColor: event.target.value }, () => {
      this.updateLandmarkSizes();
    });
  };

  // Delete the currently selected landmark (free mode)
  private deleteSelectedLandmark = (): void => {
    if (!this.props.selectedPoint) return;
    const idToDelete = this.props.selectedPoint.id;

    // Save history for undo
    this.saveToHistory();

    // Filter out the deleted point
    const updatedOriginal = this.props.originalScatterData.filter(p => p.id !== idToDelete);
    const updatedDisplay = this.props.scatterData.filter(p => p.id !== idToDelete);

    // Clear selection and update data — componentDidUpdate detects length change and re-renders
    this.props.onPointSelect(null);
    this.emitScatterDataUpdate(updatedDisplay, updatedOriginal);
  };

  // Toggle label visibility
  private toggleLabels = (): void => {
    this.setState({ showLabels: !this.state.showLabels }, () => {
      this.renderSVG();
    });
  };

  // Reset history for new image
  private resetHistory = (): void => {
    this.positionHistory = [];
    this.pendingMove = null;
    this.isDragging = false;
    this.currentImageId = this.props.currentImageURL;
  };

  // Toggle transparency mode
  private toggleTransparency = (): void => {
    this.isTransparentMode = !this.isTransparentMode;
    this.updateLandmarkTransparency();
  };

  // Toggle outline mode
  private toggleOutlineMode = (): void => {
    this.isOutlineMode = !this.isOutlineMode;
    this.updateLandmarkOutline();
  };

  // Toggle bounding boxes visibility
  private toggleBoundingBoxes = (): void => {
    this.setState({ showBoundingBoxes: !this.state.showBoundingBoxes }, () => {
      // Re-render SVG to show/hide bounding boxes
      this.renderSVG();
    });
  };

  // Toggle controls panel
  private toggleControls = (): void => {
    this.setState({ showControls: !this.state.showControls });
  };

  // Update landmark transparency
  private updateLandmarkTransparency = (): void => {
    if (!this.svgRef.current) return;
    
    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (scatterPlotGroup.empty()) return;
    
    const opacity = this.isTransparentMode ? 0.3 : 1.0;
    
    // Update circles
    scatterPlotGroup.selectAll<SVGCircleElement, Point>("circle")
      .attr("opacity", opacity);
    
    // Update text (make it slightly more visible even in transparent mode)
    scatterPlotGroup.selectAll<SVGTextElement, Point>("text")
      .attr("opacity", this.isTransparentMode ? 0.6 : 1.0);
  };

  // Update landmark outline mode
  private updateLandmarkOutline = (): void => {
    if (!this.svgRef.current) return;
    
    const svg = d3.select(this.svgRef.current);
    const scatterPlotGroup = svg.select<SVGGElement>(".scatter-points");
    if (scatterPlotGroup.empty()) return;
    
    // Update circles to show only outline when in outline mode
    scatterPlotGroup.selectAll<SVGCircleElement, Point>("circle")
      .attr("fill", this.isOutlineMode ? "transparent" : (d: Point) => {
        return this.props.selectedPoint && d.id === this.props.selectedPoint.id
          ? "yellow"
          : "red";
      })
      .attr("stroke", this.isOutlineMode ? (d: Point) => {
        return this.props.selectedPoint && d.id === this.props.selectedPoint.id
          ? "yellow"
          : "red";
      } : "none")
      .attr("stroke-width", this.isOutlineMode ? "0.5" : "0");
  };

  // Handle keyboard events
  private handleKeyDown = (event: KeyboardEvent): void => {
    if (this.props.isModalOpen || (typeof document !== "undefined" &&
        document.querySelector?.('[aria-modal="true"], dialog[open]'))) return;
    // Toggle transparency with 'T' key
    if (event.key.toLowerCase() === 't' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      this.toggleTransparency();
    }
    
    // Toggle outline mode with 'O' key
    if (event.key.toLowerCase() === 'o' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      this.toggleOutlineMode();
    }
    
    // Toggle bounding boxes with 'B' key
    if (event.key.toLowerCase() === 'b' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      this.toggleBoundingBoxes();
    }

    // Toggle labels with 'N' key
    if (event.key.toLowerCase() === 'n' && !event.ctrlKey && !event.metaKey) {
      event.preventDefault();
      this.toggleLabels();
    }

    // Delete selected landmark with Delete/Backspace (free mode)
    if ((event.key === 'Delete' || event.key === 'Backspace') && !event.ctrlKey && !event.metaKey) {
      if (this.props.selectedPoint && this.props.selectedViewType === "free") {
        event.preventDefault();
        this.deleteSelectedLandmark();
      }
    }

    // Undo with Ctrl+Z
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'z') {
      event.preventDefault();
      this.undoLastChange();
    }
  };

  // Performance optimization: Update cached scales when dimensions change
  private updateCachedScales = (): void => {
    if (!this.svgRef.current) return;
    
    const svg = d3.select(this.svgRef.current);
    const width = +svg.attr("width");
    const height = +svg.attr("height");
    
    // Only update if SVG or image dimensions changed
    if (!this.cachedScales.scaleXToImg || !this.cachedScales.scaleYToImg || 
        this.cachedScales.svgWidth !== width || this.cachedScales.svgHeight !== height ||
        this.cachedScales.imageWidth !== this.props.imageWidth ||
        this.cachedScales.imageHeight !== this.props.imageHeight) {
      this.cachedScales.scaleXToImg = d3.scaleLinear().domain([0, width]).range([0, this.props.imageWidth]);
      this.cachedScales.scaleYToImg = d3.scaleLinear().domain([0, height]).range([0, this.props.imageHeight]);
      this.cachedScales.scaleXDisplay = d3.scaleLinear().domain([0, this.props.imageWidth]).range([0, width]);
      this.cachedScales.scaleYDisplay = d3.scaleLinear().domain([0, this.props.imageHeight]).range([0, height]);
      this.cachedScales.svgWidth = width;
      this.cachedScales.svgHeight = height;
      this.cachedScales.imageWidth = this.props.imageWidth;
      this.cachedScales.imageHeight = this.props.imageHeight;
    }
  };

  // Helper function to get landmark data by ID
  private getLandmarkData = (landmarkId: number): Point | null => {
    return this.props.scatterData.find(point => point.id === landmarkId) || null;
  };

  // Handle pure clicks (no dragging) to ensure proper point selection
  private handlePointClick = (point: Point): void => {
    // Only update selection if the point is different from currently selected
    if (!this.props.selectedPoint || this.props.selectedPoint.id !== point.id) {
      this.props.onPointSelect(point);
    }
  };

  render() {
    const { dataFetched, loading, dataLoading, dataError } = this.props;
    const viewerStyles = getSVGViewerStyles(this.props.theme);

    const isDark = this.props.theme === "dark";
    const kbdStyle: React.CSSProperties = {
      background: isDark ? "rgba(255, 255, 255, 0.14)" : "#e2e8f0",
      color: isDark ? "#f8fafc" : "#0f172a",
      border: isDark ? "1px solid rgba(255, 255, 255, 0.22)" : "1px solid #cbd5e1",
      padding: "1px 5px",
      borderRadius: "4px",
      marginRight: "6px",
      fontSize: "10px",
      fontFamily: "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
      fontWeight: 600,
      boxShadow: isDark ? "0 1px 2px rgba(0, 0, 0, 0.3)" : "0 1px 2px rgba(0, 0, 0, 0.05)",
      display: "inline-block",
      lineHeight: 1.3,
    };

    return (
      <div style={viewerStyles.svgContainer}>
        {!dataFetched && !loading && this.props.uploadHistory.length === 0 && (
          <div style={viewerStyles.placeholderMessage}>
            <p>{this.props.selectedViewType === "toepads" ? "Upload one or more toepad scans" : "Upload one or more X-ray images to begin analysis"}</p>
            <p style={viewerStyles.placeholderSubtext}>
              The images will appear here
            </p>
          </div>
        )}

        {/* Info icon and expandable controls panel */}
        {dataFetched && (
          <div style={{
            position: 'absolute',
            top: '10px',
            right: '10px',
            zIndex: 1000,
          }}>
            <div style={{ display: 'flex', gap: '6px', alignItems: 'center' }}>
              {/* Info icon button */}
              <button
                onClick={this.toggleControls}
                style={{
                  width: '36px',
                  height: '36px',
                  borderRadius: '50%',
                  background: this.state.showControls
                    ? '#2563eb'
                    : isDark
                      ? 'rgba(30, 41, 59, 0.85)'
                      : 'rgba(255, 255, 255, 0.90)',
                  color: this.state.showControls ? 'white' : (isDark ? '#e2e8f0' : '#1e293b'),
                  border: isDark ? '1px solid rgba(255, 255, 255, 0.15)' : '1px solid rgba(0, 0, 0, 0.12)',
                  boxShadow: '0 2px 8px rgba(0, 0, 0, 0.15)',
                  cursor: 'pointer',
                  fontSize: '18px',
                  fontWeight: 'bold',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  transition: 'all 0.2s ease',
                  backdropFilter: 'blur(6px)',
                }}
                title="Show/hide controls (keyboard shortcuts info)"
                aria-label="Show controls and keyboard shortcuts"
              >
                ℹ
              </button>
            </div>

            {/* Expandable controls panel */}
            {this.state.showControls && (
              <div style={{
                marginTop: '8px',
                background: isDark ? 'rgba(15, 23, 42, 0.92)' : 'rgba(255, 255, 255, 0.95)',
                color: isDark ? '#e2e8f0' : '#0f172a',
                padding: '12px',
                borderRadius: '8px',
                fontSize: '12px',
                minWidth: '220px',
                maxHeight: 'calc(100vh - 140px)',
                overflowY: 'auto',
                boxShadow: isDark ? '0 8px 24px rgba(0, 0, 0, 0.45)' : '0 8px 24px rgba(0, 0, 0, 0.12)',
                border: isDark ? '1px solid rgba(255, 255, 255, 0.12)' : '1px solid rgba(0, 0, 0, 0.12)',
                backdropFilter: 'blur(8px)',
              }}>
                {/* Landmark Size slider */}
                <div style={{ marginBottom: '12px' }}>
                  <div style={{ marginBottom: '6px', fontWeight: 'bold', fontSize: '11px', opacity: 0.9 }}>
                    Landmark Size
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="10"
                    step="0.5"
                    value={this.state.landmarkSize}
                    onChange={this.handleLandmarkSizeChange}
                    style={{
                      width: '100%',
                      marginBottom: '2px'
                    }}
                  />
                  <div style={{ textAlign: 'center', fontSize: '10px', opacity: 0.7 }}>
                    {this.state.landmarkSize.toFixed(1)}px
                  </div>
                </div>

                {/* Label Size slider */}
                <div style={{ marginBottom: '12px' }}>
                  <div style={{ marginBottom: '6px', fontWeight: 'bold', fontSize: '11px', opacity: 0.9, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <span>Label Size</span>
                    <button
                      onClick={this.toggleLabels}
                      style={{
                        padding: '2px 8px',
                        fontSize: '10px',
                        background: this.state.showLabels ? '#4F7942' : '#666',
                        color: 'white',
                        border: 'none',
                        borderRadius: '3px',
                        cursor: 'pointer',
                      }}
                    >
                      {this.state.showLabels ? 'ON' : 'OFF'}
                    </button>
                  </div>
                  <input
                    type="range"
                    min="0.5"
                    max="24"
                    step="0.5"
                    value={this.state.labelSize}
                    onChange={this.handleLabelSizeChange}
                    style={{
                      width: '100%',
                      marginBottom: '2px'
                    }}
                  />
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '10px', opacity: 0.7 }}>
                    <span>{this.state.labelSize.toFixed(1)}px</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '4px' }}>
                      <span>Color</span>
                      <input
                        type="color"
                        value={this.state.labelColor}
                        onChange={this.handleLabelColorChange}
                        style={{ width: '20px', height: '16px', border: 'none', cursor: 'pointer', background: 'none' }}
                      />
                    </div>
                  </div>
                </div>

                {/* Bounding box toggle */}
                <div style={{ 
                  marginBottom: '12px',
                  display: 'flex',
                  alignItems: 'center', 
                  justifyContent: 'space-between'
                }}>
                  <span style={{ fontSize: '11px', fontWeight: 'bold', opacity: 0.9 }}>Bounding Boxes</span>
                  <button
                    onClick={this.toggleBoundingBoxes}
                    style={{
                      padding: '4px 10px',
                      fontSize: '10px',
                      background: this.state.showBoundingBoxes ? '#4CAF50' : '#666',
                      color: 'white',
                      border: 'none',
                      borderRadius: '3px',
                      cursor: 'pointer',
                    }}
                  >
                    {this.state.showBoundingBoxes ? 'ON' : 'OFF'}
                  </button>
                </div>

                {/* Keyboard shortcuts */}
                <div style={{
                  borderTop: isDark ? '1px solid rgba(255, 255, 255, 0.15)' : '1px solid rgba(0, 0, 0, 0.12)',
                  paddingTop: '10px',
                  fontSize: '10px',
                  opacity: 0.85,
                  lineHeight: 1.6
                }}>
                  <div style={{ fontWeight: 'bold', marginBottom: '6px', fontSize: '11px' }}>Keyboard Shortcuts</div>
                  <div><kbd style={kbdStyle}>Shift / Alt + Scroll / Drag</kbd> Zoom / Pan in Edit Mode</div>
                  <div><kbd style={kbdStyle}>B</kbd> Toggle bounding boxes</div>
                  <div><kbd style={kbdStyle}>T</kbd> Toggle transparency</div>
                  <div><kbd style={kbdStyle}>N</kbd> Toggle labels</div>
                  <div><kbd style={kbdStyle}>O</kbd> Toggle outline mode</div>
                  <div><kbd style={kbdStyle}>Right-click</kbd> Toggle Edit/View mode</div>
                  {this.props.selectedViewType === "free" && (
                    <div><kbd style={kbdStyle}>Delete</kbd> Remove selected point</div>
                  )}
                  <div><kbd style={kbdStyle}>Ctrl+Z</kbd> Undo</div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Subtle sleek hint overlay for Edit Mode zoom/pan */}
        {dataFetched && !loading && !dataLoading && !dataError && this.props.currentImageURL && this.props.isEditMode && !this.state.hintDismissed && (
          <div
            style={{
              position: 'absolute',
              bottom: '16px',
              left: '50%',
              transform: 'translateX(-50%)',
              maxWidth: 'calc(100% - 32px)',
              boxSizing: 'border-box',
              backgroundColor: isDark ? 'rgba(20, 24, 33, 0.90)' : 'rgba(255, 255, 255, 0.94)',
              color: isDark ? '#e2e8f0' : '#0f172a',
              padding: '7px 16px',
              borderRadius: '20px',
              fontSize: '12px',
              fontWeight: 500,
              display: 'flex',
              alignItems: 'center',
              gap: '10px',
              boxShadow: isDark ? '0 4px 16px rgba(0, 0, 0, 0.40)' : '0 4px 16px rgba(0, 0, 0, 0.12)',
              backdropFilter: 'blur(8px)',
              border: isDark ? '1px solid rgba(255, 255, 255, 0.14)' : '1px solid rgba(0, 0, 0, 0.12)',
              zIndex: 50,
              pointerEvents: 'auto',
              userSelect: 'none',
              letterSpacing: '0.2px',
            }}
            data-testid="edit-mode-zoom-hint"
          >
            <span>💡 Hold Shift (or Alt) + Scroll to zoom, Shift + Drag to pan in Edit Mode</span>
            <button
              onClick={this.dismissHint}
              style={{
                background: 'transparent',
                border: 'none',
                color: isDark ? '#94a3b8' : '#64748b',
                cursor: 'pointer',
                fontSize: '16px',
                lineHeight: 1,
                padding: '0 2px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                transition: 'color 0.15s ease',
              }}
              title="Dismiss hint"
              aria-label="Dismiss hint"
            >
              ×
            </button>
          </div>
        )}

        <svg
          ref={this.svgRef}
          xmlns="http://www.w3.org/2000/svg"
          xmlnsXlink="http://www.w3.org/1999/xlink"
          style={{
            ...viewerStyles.svg,
            ...(dataFetched ? viewerStyles.svgWithData : {}),
            cursor: this.props.isEditMode ? "crosshair" : "grab",
          }}
          onContextMenu={this.handleContextMenu}
        />

        {dataLoading && dataFetched && (
          <div style={viewerStyles.loadingOverlay}>Loading image...</div>
        )}

        {dataError && !loading && (
          <div style={viewerStyles.errorOverlay}>
            Error: {dataError.message}
          </div>
        )}
      </div>
    );
  }
}

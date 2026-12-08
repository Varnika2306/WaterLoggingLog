// Type entry point only. Metro picks MapCanvas.native.tsx on iOS/Android and
// MapCanvas.web.tsx in the browser; TypeScript needs one declaration to check against.
import React from "react";
import type { MapCanvasHandle, MapCanvasProps } from "./MapCanvas.types";

declare const MapCanvas: React.ForwardRefExoticComponent<
  MapCanvasProps & React.RefAttributes<MapCanvasHandle>
>;
export default MapCanvas;

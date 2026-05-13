import { useEffect, useRef, useState } from 'react';
import { Niivue } from '@niivue/niivue';

export default function ImagingViewer({ patientId }) {
  const canvasRef = useRef(null);
  const [error, setError] = useState(false);

  useEffect(() => {
    if (!canvasRef.current) return;

    // Initialize the WebGL Medical Viewer
    const nv = new Niivue({
      dragAndDropEnabled: false,
      backColor: [15, 23, 42, 1], // Perfectly matches your Tailwind 'dark' hex #0f172a
      show3Dcrosshair: true,
    });
    
    nv.attachTo(canvasRef.current);

    // Stream the 60MB file from FastAPI
    const volumeList = [
      {
        url: `http://localhost:8000/api/patients/${patientId}/imaging`,
        colormap: 'gray',
        opacity: 1,
        visible: true,
      },
    ];

    nv.loadVolumes(volumeList).catch(err => {
      console.error("Failed to load NIfTI volume:", err);
      setError(true);
    });

  }, [patientId]);

  if (error) {
    return (
      <div className="h-64 flex items-center justify-center text-slate-500 bg-dark rounded-lg border border-slate-700">
        No imaging data available for this patient.
      </div>
    );
  }

  return (
    <div className="w-full h-64 bg-dark rounded-lg overflow-hidden border border-slate-700 relative">
      <div className="absolute top-2 left-2 z-10 text-xs text-accent font-mono bg-dark/80 px-2 py-1 rounded">
        CT SCAN (Scroll to navigate slices)
      </div>
      {/* The WebGL Canvas */}
      <canvas ref={canvasRef} className="w-full h-full focus:outline-none" />
    </div>
  );
}
import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import { api } from '../api/client';
import { useStore } from '../store/useStore';

export default function SurvivalPlot() {
  const { selectedPatients, overrides } = useStore(); // <-- Added overrides here
  
  // The magic reference that allows Vanilla JS to talk to the React DOM
  const plotRef = useRef(null); 
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    // 1. If no patients, clear the graph using Plotly's native purge method
    if (selectedPatients.length === 0) {
      if (plotRef.current) Plotly.purge(plotRef.current);
      return;
    }

    setLoading(true);

    // 2. Fetch from your PyTorch API
    api.post('/predict/survival', { patient_ids: selectedPatients, overrides: overrides })
      .then(res => {
        const predictions = res.data.predictions;
        const traces = [];
        const colors = ['#ef4444', '#3b82f6', '#10b981', '#f59e0b'];

        // 3. Build the coordinate arrays
        predictions.forEach((p, index) => {
          const color = colors[index % colors.length];
          
          traces.push({
            x: p.plot_data.os_time,
            y: p.plot_data.os_survival,
            type: 'scatter',
            mode: 'lines',
            name: `${p.patient_id} (OS)`,
            line: { color: color, width: 3, shape: 'spline' }
          });

          traces.push({
            x: p.plot_data.pfs_time,
            y: p.plot_data.pfs_survival,
            type: 'scatter',
            mode: 'lines',
            name: `${p.patient_id} (PFS)`,
            line: { color: color, width: 2, dash: 'dash', shape: 'spline' }
          });
        });

        // 4. The Vanilla JS Draw Command (Bypassing React entirely)
        if (plotRef.current) {
          Plotly.newPlot(plotRef.current, traces, {
            paper_bgcolor: 'rgba(0,0,0,0)',
            plot_bgcolor: 'rgba(0,0,0,0)',
            font: { color: '#94a3b8' },
            margin: { t: 10, r: 20, l: 50, b: 50 },
            xaxis: { title: 'Time (Days)', gridcolor: '#334155', zerolinecolor: '#334155' },
            yaxis: { title: 'Survival Probability', gridcolor: '#334155', zerolinecolor: '#334155', range: [0, 1.05] },
            legend: { orientation: 'h', y: -0.15 },
            autosize: true
          }, { displayModeBar: false, responsive: true });
        }
      })
      .catch(err => console.error("Error fetching AI predictions:", err))
      .finally(() => setLoading(false));

  }, [selectedPatients, overrides]);

  if (selectedPatients.length === 0) return null;

  return (
    <div className="bg-panel border border-slate-700 rounded-xl p-6 shadow-2xl mb-6 relative">
      <div className="flex justify-between items-center mb-4">
        <h2 className="text-xl font-bold text-white">AI Survival Forecast (FNO Model)</h2>
        {loading && (
          <span className="flex h-3 w-3 relative">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-accent opacity-75"></span>
            <span className="relative inline-flex rounded-full h-3 w-3 bg-accent"></span>
          </span>
        )}
      </div>

      {/* The empty div where Plotly will inject the canvas */}
      <div ref={plotRef} className="w-full h-[400px]"></div>
    </div>
  );
}
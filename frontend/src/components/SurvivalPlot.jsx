import { useEffect, useRef, useState } from 'react';
import Plotly from 'plotly.js-dist-min';
import { api } from '../api/client';
import { useStore } from '../store/useStore';

// Exact replica of the Streamlit median math logic
const getMedian = (times, survivals) => {
  const idx = survivals.findIndex(s => s <= 0.5);
  if (idx === -1) return times[times.length - 1];
  if (idx === 0) return times[0];
  const t0 = times[idx - 1], t1 = times[idx];
  const s0 = survivals[idx - 1], s1 = survivals[idx];
  if (Math.abs(s1 - s0) < 1e-8) return t1;
  return t0 + ((0.5 - s0) / (s1 - s0)) * (t1 - t0);
};

export default function SurvivalPlot() {
  const { selectedPatients, overrides, aiPredictions, setAiPredictions } = useStore();
  const plotRef = useRef(null); 
  const [activeCurveTab, setActiveCurveTab] = useState('PFS');
  const [tableDetails, setTableDetails] = useState([]);

  useEffect(() => {
    if (selectedPatients.length === 0) return;

    // Fetch BOTH the AI Predictions AND the actual Patient Clinical Data simultaneously
    const predictionReq = api.post('/predict/survival', { patient_ids: selectedPatients, overrides });
    const patientReqs = selectedPatients.map(id => api.get(`/patients/${id}`));

    Promise.all([predictionReq, ...patientReqs]).then(responses => {
        const predictions = responses[0].data.predictions;
        const patientDetails = responses.slice(1).map(r => r.data);
        
        // 1. Calculate the real medians using our math helper
        predictions.forEach(p => {
            p.median_pfs = getMedian(p.plot_data.pfs_time, p.plot_data.pfs_survival);
            p.median_os = getMedian(p.plot_data.os_time, p.plot_data.os_survival);
        });

        // 2. Save to global state so the UI can update
        setAiPredictions(predictions);
        setTableDetails(patientDetails);

// --- NEW: Add dynamic resize listener for Plotly ---
        const handleResize = () => {
          if (plotRef.current) {
            Plotly.Plots.resize(plotRef.current);
          }
        };
        window.addEventListener('resize', handleResize);
        // Clean up the listener when the component unmounts
        plotRef.current.__resizeListener = handleResize;

        const traces = [];
        
        // Exact blue/orange/green/red color palette from Streamlit
        const colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'];

        // 3. Build the graph arrays
        predictions.forEach((p, index) => {
          const color = colors[index % colors.length];
          const details = patientDetails.find(d => d.patient_id === p.patient_id) || {};
          
          // Switch data dynamically based on the Red Tab (PFS vs OS)
          const obsDays = activeCurveTab === 'PFS' ? details.pfi_days : details.os_days;
          const predMedian = activeCurveTab === 'PFS' ? p.median_pfs : p.median_os;
          
          // AI Prediction Line
          // AI Prediction Line
          traces.push({
            x: activeCurveTab === 'PFS' ? p.plot_data.pfs_time : p.plot_data.os_time,
            y: activeCurveTab === 'PFS' ? p.plot_data.pfs_survival : p.plot_data.os_survival,
            type: 'scatter', mode: 'lines',
            name: `${p.patient_id}`, // Cleaned up the legend name
            line: { color: color, width: 3, shape: 'spline' }, // Slightly thicker, smoothed curves
            // NEW: Human-readable tooltips!
            hovertemplate: '<b>Day %{x:.0f}</b><br>Survival Prob: %{y:.1%}<extra></extra>' 
          });

          // Observed Historical Markers
          if (obsDays) {
            traces.push({
              x: [obsDays], y: [1.0], 
              type: 'scatter', mode: 'markers',
              name: `${p.patient_id} (obs)`,
              marker: { symbol: 'triangle-up', size: 10, color: '#ff7f0e' },
              showlegend: false
            });
            traces.push({
              x: [obsDays, obsDays], y: [0, 1],
              type: 'scatter', mode: 'lines',
              line: { dash: 'dot', color: '#1f77b4', width: 1 },
              showlegend: false
            });
          }
        });

        // 4. Draw the Plotly canvas
        if (plotRef.current) {
          Plotly.newPlot(plotRef.current, traces, {
            paper_bgcolor: 'transparent', 
            plot_bgcolor: 'transparent',
            font: { color: '#94a3b8', size: 11, family: 'Inter, sans-serif' }, // Tailwind slate-400
            margin: { t: 40, r: 20, l: 50, b: 50 },
            title: { 
              text: `${activeCurveTab} Survival Forecast (predicted) with Observed Markers`, 
              font: { size: 16, color: '#f8fafc', weight: 'bold' }, // Tailwind slate-50
              x: 0.05 // Left-align the title
            },
            xaxis: { 
              title: 'Days Post-Treatment', 
              gridcolor: 'rgba(255,255,255,0.05)', // Extremely faint grid lines
              zerolinecolor: 'rgba(255,255,255,0.1)' 
            },
            yaxis: { 
              title: 'Survival Probability', 
              gridcolor: 'rgba(255,255,255,0.05)', 
              zerolinecolor: 'rgba(255,255,255,0.1)', 
              range: [0, 1.05],
              tickformat: '.0%' // Shows 50% instead of 0.5 on the axis
            },
            legend: { 
              orientation: 'h', y: -0.2, x: 0, // Moved legend below the chart
              bgcolor: 'transparent', 
              font: { color: '#cbd5e1' }
            },
            hovermode: 'x unified' // Shows a beautiful vertical line syncing all curves on hover
          }, { displayModeBar: false, responsive: true });
        }
   }).catch(err => console.error("Error fetching AI predictions:", err));

    return () => {
      if (plotRef.current && plotRef.current.__resizeListener) {
        window.removeEventListener('resize', plotRef.current.__resizeListener);
      }
    };
  }, [selectedPatients, overrides, activeCurveTab]);

  if (selectedPatients.length === 0) return null;

  return (
    <div>
      <h2 className="text-xl font-bold text-white mb-6">Forecast curves</h2>
      
      {/* Red Curve Tabs */}
      <div className="flex gap-4 border-b border-slate-700 mb-4 text-sm font-bold">
        {['PFS', 'OS'].map(tab => (
          <button
            key={tab} onClick={() => setActiveCurveTab(tab)}
            className={`pb-2 transition-colors ${activeCurveTab === tab ? 'text-[#ff4b4b] border-b-2 border-[#ff4b4b]' : 'text-slate-400 hover:text-slate-200'}`}
          >
            {tab}
          </button>
        ))}
      </div>

      {/* The Sleek Dark Plotly Box */}
      <div className="bg-[#111418] rounded-xl p-4 mb-4 overflow-hidden border border-slate-700/50 shadow-2xl relative">
        {/* Optional decorative glow behind the chart */}
        <div className="absolute top-[-50px] left-[-50px] w-64 h-64 bg-emerald-500/5 rounded-full blur-3xl pointer-events-none"></div>
        <div ref={plotRef} className="w-full h-[450px] relative z-10"></div>
      </div>

      <p className="text-xs text-slate-400 mb-8">
        Markers: dashed line = observed time. Circle = event, triangle = censored/unknown. Cohort median observed PFS ≈ 1288 days.
      </p>

      {/* Talk Track & Table Section */}
      <div className="mt-8">
        <h3 className="text-lg font-bold text-white mb-4">Patient comparison</h3>
        
        <div className="border border-slate-700 rounded bg-[#111418] overflow-hidden mb-8">
            <div className="overflow-x-auto custom-scrollbar">
              <div className="flex min-w-max text-[11px] text-slate-400 font-bold p-2 border-b border-slate-700 bg-[#1e2329] gap-4">
                  <span className="w-6 text-right">↓</span>
                  <span className="w-24">patient_id</span>
                  <span className="w-12">split</span>
                  <span className="w-20 text-right">obs_pfs_days</span>
                  <span className="w-24 text-right">obs_pfs_event</span>
                  <span className="w-36 text-right">pred_median_pfs_days</span>
                  <span className="w-20 text-right">obs_os_days</span>
                  <span className="w-24 text-right">obs_os_event</span>
                  <span className="w-36 text-right">pred_median_os_days</span>
                  <span className="w-16">risk</span>
              </div>
              
              {selectedPatients.map((id, idx) => {
                  // Link real clinical data to real AI predictions
                  const details = tableDetails.find(d => d.patient_id === id) || {};
                  const pred = aiPredictions.find(p => p.patient_id === id) || {};
                  
                  const getVal = (key) => details[key] !== undefined && details[key] !== null ? details[key] : 'N/A';
                  
                  return (
                    <div key={id} className="flex min-w-max text-[12px] p-2 border-b border-slate-800 text-slate-300 gap-4 items-center">
                        <span className="w-6 text-right text-slate-500 text-[11px]">{idx}</span>
                        <span className="w-24 font-mono">{id}</span>
                        <span className="w-12">{details.split || 'TRAIN'}</span>
                        <span className="w-20 text-right text-white">{getVal('pfi_days')}</span>
                        <span className="w-24 text-right text-white">{getVal('pfi_event')}</span>
                        <span className="w-36 text-right text-white font-mono">{pred.median_pfs ? pred.median_pfs.toFixed(4) : 'Loading...'}</span>
                        <span className="w-20 text-right text-white">{getVal('os_days')}</span>
                        <span className="w-24 text-right text-white">{getVal('os_event')}</span>
                        <span className="w-36 text-right text-white font-mono">{pred.median_os ? pred.median_os.toFixed(4) : 'Loading...'}</span>
                        <span className={`w-16 font-bold ${pred.median_pfs < 1288 ? 'text-[#ff4b4b]' : 'text-emerald-400'}`}>
                            {pred.median_pfs ? (pred.median_pfs < 1288 ? 'High-risk' : 'Low-risk') : '...'}
                        </span>
                    </div>
                  );
              })}
            </div>
        </div>

        <h3 className="text-md font-bold text-white mb-4">How to explain this (VC/Pharma talk-track):</h3>
        <ul className="list-disc pl-5 space-y-3 text-sm text-slate-300 leading-relaxed">
          <li>The curves are a <strong>probabilistic forecast</strong> of progression and survival, conditioned on multimodal evidence.</li>
          <li>The <strong>observed marker</strong> anchors the historical outcome; the model estimates the survival distribution, not a single point.</li>
          <li>The evidence tabs show <em>why</em> a patient is high/medium/low risk (e.g., tumor burden + immune-cold signatures + driver mutations).</li>
          <li>In production, this becomes a continuously improving model trained on larger longitudinal + treatment datasets; this demo validates the end-to-end pipeline and UI.</li>
        </ul>
      </div>
    </div>
  );
}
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
          traces.push({
            x: activeCurveTab === 'PFS' ? p.plot_data.pfs_time : p.plot_data.os_time,
            y: activeCurveTab === 'PFS' ? p.plot_data.pfs_survival : p.plot_data.os_survival,
            type: 'scatter', mode: 'lines',
            name: `${p.patient_id} (pred median=${predMedian ? Math.round(predMedian) : '...'}d)`,
            line: { color: color, width: 2 }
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
            paper_bgcolor: '#ffffff', // White background exactly like screenshot
            plot_bgcolor: '#ffffff',
            font: { color: '#000000', size: 10 },
            margin: { t: 30, r: 20, l: 40, b: 40 },
            title: { text: `${activeCurveTab} Survival Forecast (predicted) with Observed Markers`, font: { size: 14 } },
            xaxis: { title: 'Days', gridcolor: '#eeeeee', zerolinecolor: '#dddddd' },
            yaxis: { title: 'Survival probability', gridcolor: '#eeeeee', zerolinecolor: '#dddddd', range: [0, 1.05] },
            legend: { orientation: 'h', y: 0.05, x: 0.05, bgcolor: 'rgba(255,255,255,0.8)', bordercolor: '#ccc', borderwidth: 1 },
          }, { displayModeBar: false, responsive: true });
        }
    }).catch(err => console.error("Error fetching AI predictions:", err));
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

      {/* The White Plotly Box */}
      <div className="bg-white rounded p-1 mb-4 overflow-hidden border border-slate-600 shadow-xl">
        <div ref={plotRef} className="w-full h-[400px]"></div>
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
import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { ChevronDown, ChevronRight, Search, Download, Maximize2, Eye } from 'lucide-react';
import { useStore } from '../store/useStore';

export default function PatientCard({ patientId }) {
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('Imaging');
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const { showScenarios, overrides, setOverride, aiPredictions } = useStore();
  const [scenarioOpen, setScenarioOpen] = useState(true);

  useEffect(() => {
    api.get(`/patients/${patientId}`).then(res => setData(res.data));
  }, [patientId]);

  if (!data) return (
    <div className="animate-pulse w-full">
      {/* Title Skeleton */}
      <div className="h-8 bg-slate-800/80 rounded w-3/4 mb-8"></div>
      
      {/* Big Metrics Skeleton */}
      <div className="flex flex-wrap gap-4 md:gap-8 mb-8">
        {[1, 2, 3].map((i) => (
          <div key={i} className="w-[45%] sm:w-auto">
            <div className="h-3 bg-slate-800/60 rounded w-20 mb-3"></div>
            <div className="h-10 bg-slate-800/80 rounded w-28"></div>
          </div>
        ))}
      </div>

      {/* Accordion Skeleton */}
      <div className="h-12 bg-[#1f2937]/30 rounded w-full mb-8 border border-slate-800"></div>

      {/* Table Skeleton */}
      <div className="h-64 bg-[#111418]/50 rounded w-full border border-slate-800 overflow-hidden">
         <div className="h-8 bg-slate-800/40 w-full border-b border-slate-800"></div>
         {[1, 2, 3, 4, 5].map(i => (
           <div key={i} className="h-10 bg-transparent w-full border-b border-slate-800/50"></div>
         ))}
      </div>
    </div>
  );

  const getVal = (key, decimals = 2) => {
    const val = data[key];
    return typeof val === 'number' ? val.toFixed(decimals) : (val || 'N/A');
  };

  const pred = aiPredictions.find(p => p.patient_id === patientId);

  // 1. Advanced Tab Filtering (Perfectly matched to your Streamlit app.py)
  const tabs = [
    { id: 'Imaging', filterFn: (k) => k.startsWith('tumor_') || k.startsWith('rad_') },
    { id: 'RNA + signatures', filterFn: (k) => k.endsWith('_expr') || k.startsWith('sig_') },
    { id: 'Mutations + TMB', filterFn: (k) => k.startsWith('mut_') || k.includes('tmb_') || k.includes('maf_') },
    { id: 'Clinical', filterFn: (k) => k.includes('age') || k.includes('ajcc') || k.includes('stage') || k.includes('smoke') || k.includes('gender') || k.includes('sex') || k.includes('pfi_') || k.includes('os_') },
    { id: 'Biospecimen', filterFn: (k) => k.startsWith('bio_') },
    { id: 'Treatment', filterFn: (k) => k.startsWith('tx_') },
    { id: 'Raw profile', filterFn: () => true } // Shows everything
  ];

  // 2. The Crash-Proof Value Renderer
  const renderValue = (val) => {
    if (val === null || val === undefined) return 'N/A';
    if (typeof val === 'number') return val.toFixed(4);
    if (typeof val === 'object') return JSON.stringify(val); // Prevents the White Screen of Death!
    return String(val);
  };

  const activeTabDef = tabs.find(t => t.id === activeTab);

  return (
    <div className="text-slate-300">
      
      {/* --- THE STREAMLIT SCENARIO TOGGLE PANEL --- */}
      {showScenarios && (
        <div className="border border-slate-700 rounded bg-[#1f2937]/40 mb-6 overflow-hidden">
          <button 
            onClick={() => setScenarioOpen(!scenarioOpen)}
            className="w-full flex items-center gap-2 p-3 text-sm text-slate-300 hover:bg-slate-700/50 transition border-b border-slate-700"
          >
            {scenarioOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            Scenario toggling controls
          </button>
          
          {scenarioOpen && (
            <div className="p-6 pt-5">
              <h4 className="text-white font-bold text-[17px] mb-1">Scenario toggling (what-if)</h4>
              <p className="text-xs text-slate-400 mb-6">Optional: adjust a few features to simulate a hypothetical change (no retraining).</p>

              <h5 className="text-white font-bold text-[13px] mb-3">Driver mutation flags</h5>
              {/* Added grid-cols-2 for phones, sm:grid-cols-3 for large phones, md:grid-cols-4 for tablets */}
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-y-2 gap-x-2 mb-5">
                {['FGFR', 'KRAS', 'STK11', 'TP53', 'KEAP1', 'CDKN2A'].map(mut => (
                  <label key={mut} className="flex items-center gap-2 text-slate-300 text-[13px] cursor-pointer">
                    <input 
                      type="checkbox" 
                      checked={!!overrides[`mut_${mut}`]} 
                      onChange={() => setOverride(`mut_${mut}`, !overrides[`mut_${mut}`])} 
                      className="accent-[#ff4b4b] w-4 h-4 rounded-sm" 
                    />
                    {mut}
                  </label>
                ))}
              </div>

              <h5 className="text-white font-bold text-[13px] mb-2">TMB (mut/Mb)</h5>
              <div className="mb-8 relative pt-6">
                 <div className="absolute top-0 w-full flex justify-center">
                    <span className="text-[#ff4b4b] text-[12px] font-mono">{overrides.tmb !== undefined ? overrides.tmb : (data.tmb || 18.7).toFixed(2)}</span>
                 </div>
                 <input 
                   type="range" min="0" max="100" step="0.1" 
                   value={overrides.tmb !== undefined ? overrides.tmb : (data.tmb || 18.7)} 
                   onChange={(e) => setOverride('tmb', parseFloat(e.target.value))} 
                   className="w-full accent-[#ff4b4b]" 
                 />
              </div>

              <h5 className="text-white font-bold text-[13px] mb-3">Treatment presence flags</h5>
              {/* Added flex-wrap for phones */}
              <div className="flex flex-wrap gap-4 md:gap-8">
                {['pharma', 'radiation', 'surgery'].map(tx => (
                  <label key={tx} className="flex items-center gap-2 text-slate-300 text-[13px] cursor-pointer">
                    <input 
                      type="checkbox" 
                      checked={!!overrides[`treat_${tx}`]} 
                      onChange={() => setOverride(`treat_${tx}`, !overrides[`treat_${tx}`])} 
                      className="accent-[#ff4b4b] w-4 h-4 rounded-sm" 
                    />
                    had {tx}
                  </label>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Streamlit Title */}
      <h3 className="text-xl font-bold text-white mb-6">
        {patientId} • {data.split || "TRAIN"} • <span className="text-slate-300 font-normal">Low-risk</span>
      </h3>

      {/* Streamlit Big Metrics */}
      {/* ✅ NEW: Tighter Metrics Block */}
      <div className="flex flex-wrap gap-4 md:gap-6 mb-5 border-b border-slate-800/60 pb-5">
        <div className="w-[45%] sm:w-auto">
          <p className="text-[10px] text-slate-400 mb-0.5 font-semibold uppercase tracking-wider">Pred median PFS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
            {pred ? `${Math.round(pred.median_pfs)} d` : '...'}
          </p>
        </div>
        <div className="w-[45%] sm:w-auto">
          <p className="text-[10px] text-slate-400 mb-0.5 font-semibold uppercase tracking-wider">Pred median OS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
             {pred ? `${Math.round(pred.median_os)} d` : '...'}
          </p>
        </div>
        <div className="w-full sm:w-auto mt-2 sm:mt-0">
          <p className="text-[10px] text-slate-400 mb-0.5 font-semibold uppercase tracking-wider">Observed PFS / OS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
             {getVal('pfi_days', 0)} / {getVal('os_days', 0)} <span className="text-lg text-slate-500">d</span>
          </p>
        </div>
      </div>
      {/* Streamlit Accordion */}
      <div className="border border-slate-700 rounded bg-[#1f2937]/50 mb-8 overflow-hidden">
        <button 
          onClick={() => setEvidenceOpen(!evidenceOpen)}
          className="w-full flex items-center gap-2 p-3 text-sm text-slate-300 hover:bg-slate-700/50 transition"
        >
          {evidenceOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
          Quick evidence (why the curve looks like this)
        </button>
        {evidenceOpen && (
          <div className="p-4 pt-0 border-t border-slate-700">
            <ul className="list-disc pl-5 space-y-1.5 text-[13px] mt-3 mb-2 text-slate-300">
              <li><strong className="text-white">Imaging:</strong> tumor volume={getVal('tumor_volume_ml')} mL</li>
              <li><strong className="text-white">Imaging:</strong> longest diameter={getVal('tumor_longest_diam_mm')} mm</li>
              <li><strong className="text-white">Omics signature:</strong> proliferation={getVal('sig_proliferation')}</li>
              <li><strong className="text-white">Omics signature:</strong> EMT/invasion={getVal('sig_emt_invasion')}</li>
              {/* NEW: Added Immune/IFN */}
              <li><strong className="text-white">Omics signature:</strong> immune/IFN={getVal('sig_immune_ifn')}</li>
              <li><strong className="text-white">Omics signature:</strong> hypoxia={getVal('sig_hypoxia')}</li>
              {/* NEW: Added Angiogenesis */}
              <li><strong className="text-white">Omics signature:</strong> angiogenesis/VEGF={getVal('sig_angiogenesis')}</li>
              {/* UPDATED: Added the approx symbol to TMB */}
              <li><strong className="text-white">Genomics:</strong> TMB≈{getVal('tmb_mut_mb')} mut/Mb</li>
            </ul>
          </div>
        )}
      </div>

      {/* Streamlit Red Tabs & Action Icons */}
      <div className="flex justify-between items-end border-b border-slate-700 mb-4">
        <div className="flex gap-4 text-[13px] font-bold overflow-x-auto hide-scrollbar pb-2">
          {tabs.map(tab => (
            <button
              key={tab.id} onClick={() => setActiveTab(tab.id)}
              className={`whitespace-nowrap transition-colors ${activeTab === tab.id ? 'text-[#ff4b4b]' : 'text-slate-400 hover:text-slate-200'}`}
            >
              {tab.id}
            </button>
          ))}
        </div>
        
        <div className="flex gap-2 text-slate-400 pb-2 pl-4 shrink-0">
           <Eye size={14} className="hover:text-white cursor-pointer" />
           <Download size={14} className="hover:text-white cursor-pointer" />
           <Search size={14} className="hover:text-white cursor-pointer" />
           <Maximize2 size={14} className="hover:text-white cursor-pointer" />
        </div>
      </div>

      {/* Streamlit Table */}
      <div className="border border-slate-700 rounded bg-[#111418] overflow-hidden max-h-64 overflow-y-auto custom-scrollbar">
        <div className="flex p-2 border-b border-slate-700 text-[12px] text-slate-400 font-bold bg-[#1e2329] sticky top-0">
          <span className="w-1/3"></span>
          <span className="w-2/3">value</span>
        </div>
        

        {/* Safe rendering loop! */}
        {Object.entries(data)
          .filter(([key]) => activeTabDef.filterFn(key))
          .map(([key, value]) => (
          <div key={key} className="flex px-2 py-1.5 border-b border-slate-800/50 text-[12px] hover:bg-slate-800/30 transition-colors">
            <span className="w-1/3 text-slate-300 pr-4 truncate" title={key}>{key}</span>
            <span className="w-2/3 text-white font-mono break-all">{renderValue(value)}</span>
          </div>
        ))}
        
      </div> 

      {/* Disclaimer Note */}
      <div className="mt-6 text-xs text-slate-500 border-t border-slate-800/50 pt-4 leading-relaxed">
        Notes: observed times are read from cohort tables. Predicted curves come from the trained Stage-2 model. Scenario toggling is an inference-time what-if (no retraining).
      </div>

    </div>
  );
}
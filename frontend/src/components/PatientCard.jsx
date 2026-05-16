import { useEffect, useState } from 'react';
import { api } from '../api/client';
import { ChevronDown, ChevronRight, Search, Download, Maximize2, Eye, Minimize2, X } from 'lucide-react';
import { useStore } from '../store/useStore';

export default function PatientCard({ patientId }) {
  const [data, setData] = useState(null);
  const [activeTab, setActiveTab] = useState('Imaging');
  const [evidenceOpen, setEvidenceOpen] = useState(true);
  const [scenarioOpen, setScenarioOpen] = useState(true);
  
  // NEW STATES FOR TABLE CONTROLS
  const [isCompact, setIsCompact] = useState(true);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [featureSearch, setFeatureSearch] = useState('');
  const [isMaximized, setIsMaximized] = useState(false);

  const { showScenarios, overrides, setOverride, aiPredictions } = useStore();

  useEffect(() => {
    api.get(`/patients/${patientId}`).then(res => setData(res.data));
  }, [patientId]);

  if (!data) return (
    <div className="animate-pulse w-full">
      <div className="h-6 bg-slate-800/80 rounded w-3/4 mb-6"></div>
      <div className="flex flex-wrap gap-4 md:gap-6 mb-6">
        {[1, 2, 3].map((i) => (
          <div key={i} className="w-[45%] sm:w-auto">
            <div className="h-2.5 bg-slate-800/60 rounded w-20 mb-2"></div>
            <div className="h-8 bg-slate-800/80 rounded w-28"></div>
          </div>
        ))}
      </div>
      <div className="h-10 bg-[#1f2937]/30 rounded w-full mb-6 border border-slate-800"></div>
      <div className="h-48 bg-[#111418]/50 rounded w-full border border-slate-800"></div>
    </div>
  );

  const getVal = (key, decimals = 2) => {
    const val = data[key];
    return typeof val === 'number' ? val.toFixed(decimals) : (val || 'N/A');
  };

  const pred = aiPredictions.find(p => p.patient_id === patientId);

  const tabs = [
    { id: 'Imaging', filterFn: (k) => k.startsWith('tumor_') || k.startsWith('rad_') },
    { id: 'RNA + signatures', filterFn: (k) => k.endsWith('_expr') || k.startsWith('sig_') },
    { id: 'Mutations + TMB', filterFn: (k) => k.startsWith('mut_') || k.includes('tmb_') || k.includes('maf_') },
    { id: 'Clinical', filterFn: (k) => k.includes('age') || k.includes('ajcc') || k.includes('stage') || k.includes('smoke') || k.includes('gender') || k.includes('sex') || k.includes('pfi_') || k.includes('os_') },
    { id: 'Biospecimen', filterFn: (k) => k.startsWith('bio_') },
    { id: 'Treatment', filterFn: (k) => k.startsWith('tx_') },
    { id: 'Raw profile', filterFn: () => true }
  ];

  const renderValue = (val) => {
    if (val === null || val === undefined) return 'N/A';
    if (typeof val === 'number') return val.toFixed(4);
    if (typeof val === 'object') return JSON.stringify(val);
    return String(val);
  };

  const activeTabDef = tabs.find(t => t.id === activeTab);

  // NEW: Download CSV Logic
  const handleDownload = () => {
    const rows = Object.entries(data).filter(([key]) => activeTabDef.filterFn(key));
    const csvContent = "data:text/csv;charset=utf-8," 
      + "Feature,Value\n" 
      + rows.map(e => `${e[0]},${renderValue(e[1]).replace(/,/g, '')}`).join("\n"); // Strip commas from values just in case
    
    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", `${patientId}_${activeTab.replace(/\s+/g, '_')}.csv`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Build the table rows based on active tab AND search filter
  const tableRows = Object.entries(data)
    .filter(([key]) => activeTabDef.filterFn(key))
    .filter(([key]) => key.toLowerCase().includes(featureSearch.toLowerCase()));

  // The Table Component (Extracted to reuse in normal and maximized mode)
  const DataTable = ({ isModal = false }) => (
    <div className={`border border-slate-800 bg-[#0a0f18] overflow-hidden shadow-inner flex flex-col ${isModal ? 'h-[80vh] rounded-xl' : 'max-h-60 rounded-lg'}`}>
      
      {/* Dynamic Search Bar Component */}
      {isSearchOpen && !isModal && (
        <div className="px-3 py-2 bg-[#111418] border-b border-slate-800 flex items-center gap-2">
          <Search size={14} className="text-slate-500" />
          <input 
            autoFocus
            type="text" 
            placeholder="Filter features..." 
            value={featureSearch}
            onChange={(e) => setFeatureSearch(e.target.value)}
            className="bg-transparent border-none focus:outline-none text-[12px] text-white w-full placeholder:text-slate-600"
          />
          <X size={14} className="text-slate-500 cursor-pointer hover:text-white" onClick={() => { setIsSearchOpen(false); setFeatureSearch(''); }} />
        </div>
      )}

      <div className={`flex px-3 py-1.5 border-b border-slate-800 text-[11px] text-slate-500 font-bold bg-[#151b26] sticky top-0 uppercase tracking-wider z-10 ${isModal ? 'text-[13px] py-3' : ''}`}>
        <span className="w-1/3">Feature</span>
        <span className="w-2/3">Value</span>
      </div>
      
      <div className={`overflow-y-auto custom-scrollbar ${isModal ? 'flex-1' : ''}`}>
        {tableRows.length > 0 ? tableRows.map(([key, value]) => (
          <div key={key} className={`flex px-3 border-b border-slate-800/50 hover:bg-slate-800/30 transition-colors ${isCompact && !isModal ? 'py-1 text-[12px]' : 'py-2.5 text-[13px]'} ${isModal ? 'py-3 text-[14px]' : ''}`}>
            <span className="w-1/3 text-slate-400 pr-4 truncate" title={key}>{key}</span>
            <span className="w-2/3 text-slate-200 font-mono break-all">{renderValue(value)}</span>
          </div>
        )) : (
          <div className="p-4 text-center text-slate-500 text-[12px]">No features match your search.</div>
        )}
      </div>
    </div>
  );

  return (
    <div className="text-slate-300">
      
      {/* ... [SCENARIO PANEL REMAINS EXACTLY THE SAME] ... */}
      {showScenarios && (
        <div className="border border-slate-800 rounded bg-[#1f2937]/30 mb-5 overflow-hidden">
          <button onClick={() => setScenarioOpen(!scenarioOpen)} className="w-full flex items-center gap-2 p-2.5 text-[13px] font-semibold text-slate-300 hover:bg-slate-800/50 transition border-b border-slate-800">
            {scenarioOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Scenario toggling controls
          </button>
          {scenarioOpen && (
            <div className="p-4 pt-3">
              <h4 className="text-white font-bold text-[14px] mb-1 tracking-tight">Scenario toggling (what-if)</h4>
              <p className="text-[11px] text-slate-400 mb-4">Optional: adjust a few features to simulate a hypothetical change (no retraining).</p>
              <h5 className="text-slate-200 font-semibold text-[11px] uppercase tracking-wider mb-2">Driver mutation flags</h5>
              <div className="grid grid-cols-2 sm:grid-cols-3 gap-y-2 gap-x-2 mb-4">
                {['FGFR', 'KRAS', 'STK11', 'TP53', 'KEAP1', 'CDKN2A'].map(mut => (
                  <label key={mut} className="flex items-center gap-2 text-slate-300 text-[12px] cursor-pointer">
                    <input type="checkbox" checked={!!overrides[`mut_${mut}`]} onChange={() => setOverride(`mut_${mut}`, !overrides[`mut_${mut}`])} className="accent-[#ff4b4b] w-3.5 h-3.5 rounded-sm" /> {mut}
                  </label>
                ))}
              </div>
              <h5 className="text-slate-200 font-semibold text-[11px] uppercase tracking-wider mb-1">TMB (mut/Mb)</h5>
              <div className="mb-4 relative pt-5">
                 <div className="absolute top-0 w-full flex justify-center">
                    <span className="text-[#ff4b4b] text-[11px] font-mono font-bold bg-slate-900/80 px-1 rounded">{overrides.tmb !== undefined ? overrides.tmb : (data.tmb || 18.7).toFixed(2)}</span>
                 </div>
                 <input type="range" min="0" max="100" step="0.1" value={overrides.tmb !== undefined ? overrides.tmb : (data.tmb || 18.7)} onChange={(e) => setOverride('tmb', parseFloat(e.target.value))} className="w-full accent-[#ff4b4b] h-1" />
              </div>
              <h5 className="text-slate-200 font-semibold text-[11px] uppercase tracking-wider mb-2">Treatment presence flags</h5>
              <div className="flex flex-wrap gap-3 md:gap-6">
                {['pharma', 'radiation', 'surgery'].map(tx => (
                  <label key={tx} className="flex items-center gap-2 text-slate-300 text-[12px] cursor-pointer">
                    <input type="checkbox" checked={!!overrides[`treat_${tx}`]} onChange={() => setOverride(`treat_${tx}`, !overrides[`treat_${tx}`])} className="accent-[#ff4b4b] w-3.5 h-3.5 rounded-sm" /> had {tx}
                  </label>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      <h3 className="text-lg font-bold text-white mb-4 tracking-tight">
        {patientId} • <span className="text-slate-400">{data.split || "TRAIN"}</span> • <span className="text-emerald-400 font-normal text-[15px]">Low-risk</span>
      </h3>

      {/* POLISH: Anchored Hero Metrics (text-slate-400 font-bold) */}
      <div className="flex flex-wrap gap-4 md:gap-6 mb-5 border-b border-slate-800/60 pb-5">
        <div className="w-[45%] sm:w-auto">
          <p className="text-[10px] text-slate-400 mb-0.5 font-bold uppercase tracking-wider">Pred median PFS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
            {pred ? `${Math.round(pred.median_pfs)}` : '...'} <span className="text-[16px] text-slate-500 font-normal">d</span>
          </p>
        </div>
        <div className="w-[45%] sm:w-auto">
          <p className="text-[10px] text-slate-400 mb-0.5 font-bold uppercase tracking-wider">Pred median OS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
             {pred ? `${Math.round(pred.median_os)}` : '...'} <span className="text-[16px] text-slate-500 font-normal">d</span>
          </p>
        </div>
        <div className="w-full sm:w-auto mt-1 sm:mt-0">
          <p className="text-[10px] text-slate-400 mb-0.5 font-bold uppercase tracking-wider">Observed PFS / OS</p>
          <p className="text-2xl sm:text-3xl text-white font-medium tracking-tight">
             {getVal('pfi_days', 0)} <span className="text-slate-600 font-light mx-1">/</span> {getVal('os_days', 0)} <span className="text-[16px] text-slate-500 font-normal">d</span>
          </p>
        </div>
      </div>

      <div className="border border-slate-800 rounded bg-[#1f2937]/20 mb-6 overflow-hidden">
        <button onClick={() => setEvidenceOpen(!evidenceOpen)} className="w-full flex items-center gap-2 p-2.5 text-[13px] font-semibold text-slate-300 hover:bg-slate-800/50 transition">
          {evidenceOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />} Quick evidence (clinical drivers)
        </button>
        {evidenceOpen && (
          <div className="p-3 pt-0 border-t border-slate-800">
            <ul className="list-disc pl-5 space-y-1.5 text-[12.5px] mt-2 mb-1 text-slate-300">
              <li><strong className="text-slate-100">Imaging:</strong> tumor volume = {getVal('tumor_volume_ml')} mL</li>
              <li><strong className="text-slate-100">Imaging:</strong> longest diameter = {getVal('tumor_longest_diam_mm')} mm</li>
              <li><strong className="text-slate-100">Omics:</strong> proliferation = {getVal('sig_proliferation')}</li>
              <li><strong className="text-slate-100">Omics:</strong> EMT/invasion = {getVal('sig_emt_invasion')}</li>
              <li><strong className="text-slate-100">Omics:</strong> immune/IFN = {getVal('sig_immune_ifn')}</li>
              <li><strong className="text-slate-100">Omics:</strong> hypoxia = {getVal('sig_hypoxia')}</li>
              <li><strong className="text-slate-100">Omics:</strong> angiogenesis/VEGF = {getVal('sig_angiogenesis')}</li>
              <li><strong className="text-slate-100">Genomics:</strong> TMB ≈ {getVal('tmb_mut_mb')} mut/Mb</li>
            </ul>
          </div>
        )}
      </div>

      <div className="flex justify-between items-end border-b border-slate-800 mb-3 relative">
        <div className="flex gap-4 text-[12px] font-bold overflow-x-auto hide-scrollbar pb-2 uppercase tracking-wide">
          {tabs.map(tab => (
            <button
              key={tab.id} 
              onClick={() => { setActiveTab(tab.id); setIsSearchOpen(false); setFeatureSearch(''); }}
              className={`whitespace-nowrap transition-colors ${activeTab === tab.id ? 'text-[#ff4b4b]' : 'text-slate-500 hover:text-slate-300'}`}
            >
              {tab.id}
            </button>
          ))}
        </div>
        
        {/* POLISH: Fully Functional Interactive Icons */}
        <div className="flex gap-3 text-slate-500 pb-2 pl-4 shrink-0 bg-transparent">
           <Eye size={15} onClick={() => setIsCompact(!isCompact)} title="Toggle Row Density" className={`cursor-pointer transition-colors ${isCompact ? 'hover:text-slate-300' : 'text-slate-200'}`} />
           <Download size={15} onClick={handleDownload} title="Download CSV" className="hover:text-[#ff4b4b] cursor-pointer transition-colors" />
           <Search size={15} onClick={() => setIsSearchOpen(!isSearchOpen)} title="Search Features" className={`cursor-pointer transition-colors ${isSearchOpen ? 'text-[#ff4b4b]' : 'hover:text-slate-300'}`} />
           <Maximize2 size={15} onClick={() => setIsMaximized(true)} title="Maximize Table" className="hover:text-slate-300 cursor-pointer transition-colors" />
        </div>
      </div>

      {/* Render the normal inline table */}
      <DataTable />

      {/* The Disclaimer Note */}
      <div className="mt-5 text-[11px] text-slate-500 border-t border-slate-800/60 pt-3 leading-relaxed">
        Notes: observed times are read from cohort tables. Predicted curves come from the trained Stage-2 model. Scenario toggling is an inference-time what-if (no retraining).
      </div>

      {/* FULL-SCREEN MODAL LAYER */}
      {isMaximized && (
        <div className="fixed inset-0 z-[100] bg-slate-950/90 backdrop-blur-sm flex items-center justify-center p-4 md:p-8">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl shadow-2xl w-full max-w-5xl flex flex-col">
            
            <div className="flex justify-between items-center p-5 border-b border-slate-800">
              <div>
                <h2 className="text-xl font-bold text-white tracking-tight">{patientId} <span className="text-slate-500 font-normal">— {activeTab} Data</span></h2>
              </div>
              <div className="flex gap-4">
                {/* Maximize Modal Search Bar */}
                <div className="relative">
                  <Search size={14} className="absolute left-3 top-2.5 text-slate-500" />
                  <input 
                    type="text" placeholder="Filter features..." value={featureSearch} onChange={(e) => setFeatureSearch(e.target.value)}
                    className="bg-[#111418] border border-slate-700 rounded-md py-1.5 pl-9 pr-3 text-[13px] text-white focus:outline-none focus:border-[#ff4b4b] w-64"
                  />
                </div>
                <button onClick={handleDownload} className="flex items-center gap-2 bg-slate-800 hover:bg-slate-700 text-slate-200 px-3 py-1.5 rounded-md text-[13px] font-semibold transition-colors">
                  <Download size={14} /> Download CSV
                </button>
                <button onClick={() => setIsMaximized(false)} className="p-1.5 hover:bg-slate-800 rounded-md text-slate-400 hover:text-white transition-colors">
                  <Minimize2 size={18} />
                </button>
              </div>
            </div>

            <div className="p-6 bg-[#0a0f18] rounded-b-2xl">
              <DataTable isModal={true} />
            </div>

          </div>
        </div>
      )}

    </div>
  );
}
import { useEffect, useState, useRef } from 'react';
import { api } from '../api/client';
import { useStore } from '../store/useStore';
import { ChevronDown, X, XCircle, ChevronLeft } from 'lucide-react';

export default function Sidebar() {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState("");
  const [dropdownOpen, setDropdownOpen] = useState(false);
  const dropdownRef = useRef(null);
  
  const { mode, setMode, selectedPatients, togglePatient, showScenarios, setShowScenarios, clearOverrides, sidebarOpen, toggleSidebar } = useStore();
  
  useEffect(() => {
    api.get('/patients').then(res => {
      setPatients(res.data.patients);
    });

    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) setDropdownOpen(false);
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const filteredPatients = patients.filter(p => p.id.toLowerCase().includes(search.toLowerCase()));
  const availablePatients = patients.filter(p => !selectedPatients.includes(p.id));

  return (
    // 1. UPDATED BACKGROUND: Changed from #1e2329 to slate-900 to match the Deep Canvas layout
    <div className={`fixed md:relative z-50 h-screen bg-slate-900 border-slate-800 flex flex-col shrink-0 transition-all duration-300 ease-in-out overflow-hidden ${sidebarOpen ? 'w-[85vw] sm:w-[340px] border-r shadow-2xl md:shadow-none' : 'w-0 border-r-0'}`}>
      
      <div className="w-[85vw] sm:w-[340px] h-full flex flex-col overflow-y-auto custom-scrollbar font-sans text-sm">
        
        {/* Header */}
        <div className="p-4 border-b border-slate-800/60 bg-slate-900/50 flex justify-between items-center">
     
          <button onClick={toggleSidebar} className="text-slate-500 hover:text-white transition-colors p-1 rounded-md hover:bg-slate-800">
            <ChevronLeft size={18} />
          </button>
        </div>

        {/* Patient Selection Section */}
        <div className="p-5 flex-1 pb-20">

          <div className="mb-5">
            <h3 className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider mb-3">Analysis Mode</h3>
            <div className="flex flex-col gap-2.5">
              <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white transition-colors text-[13px]">
                <input type="radio" checked={mode === 'Single patient'} onChange={() => {setMode('Single patient'); clearOverrides();}} className="accent-[#ff4b4b] w-3.5 h-3.5" />
                Single patient
              </label>
              <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white transition-colors text-[13px]">
                <input type="radio" checked={mode === 'Compare patients'} onChange={() => setMode('Compare patients')} className="accent-[#ff4b4b] w-3.5 h-3.5" />
                Compare patients
              </label>
            </div>
          </div>

          <div className="mb-5">
            <label className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider block mb-2">Search ID</label>
            <input 
              type="text" value={search} onChange={(e) => setSearch(e.target.value)} placeholder="e.g. 4625..."
              // 2. UPDATED INPUT: Slate-950 background for depth
              className="w-full bg-slate-950 border border-slate-800 rounded-md px-3 py-1.5 text-[12px] text-white focus:outline-none focus:border-slate-600 placeholder:text-slate-600 transition-colors"
            />
          </div>

          {/* Streamlit Data Table (View Only) - Densified */}
          <div className="border border-slate-800 rounded-md bg-slate-950 overflow-hidden mb-6 shadow-inner">
            {/* Combined X and Y overflow into one container */}
            <div className="overflow-auto max-h-52 custom-scrollbar relative">
              
              {/* Sticky Header */}
              <div className="flex min-w-max text-[10px] text-slate-500 font-bold p-2 border-b border-slate-800 bg-[#151b26] gap-3 uppercase tracking-wider sticky top-0 z-10">
                <span className="w-6 text-right pr-1"></span>
                <span className="w-24">patient_id</span>
                <span className="w-12">split</span>
                <span className="w-16 text-right">pfi_days</span>
                <span className="w-16 text-right">pfi_event</span>
              </div>
              
              {/* Table Body (No extra overflow wrappers needed) */}
              <div>
                {filteredPatients.map((p, idx) => (
                  <div key={p.id} className="flex min-w-max text-[12px] p-1.5 border-b border-slate-800/50 text-slate-400 gap-3 hover:bg-slate-800/30 transition-colors">
                    <span className="w-6 text-right pr-1 text-slate-600 text-[10px]">{idx}</span>
                    <span className="w-24 font-mono text-slate-300">{p.id}</span>
                    <span className="w-12 text-[10px]">{p.split}</span>
                    <span className="w-16 text-right font-mono">{p.pfi_days !== null ? p.pfi_days : 'N/A'}</span>
                    <span className="w-16 text-right font-mono">{p.pfi_event !== null ? p.pfi_event : 'N/A'}</span>
                  </div>
                ))}
              </div>
              
            </div>
          </div>

          {/* THE CUSTOM STREAMLIT MULTI-SELECT DROPDOWN */}
          <div className="relative mb-8" ref={dropdownRef}>
            <label className="text-[11px] font-semibold text-slate-500 uppercase tracking-wider block mb-2">
              {mode === 'Single patient' ? 'Select a patient' : 'Select up to 4 patients'}
            </label>
            
            <div 
              // 3. UPDATED SELECT BOX: Deep slate-950
              className="min-h-[42px] w-full bg-slate-950 border border-slate-800 rounded-md p-1.5 flex flex-wrap gap-1.5 items-center cursor-pointer hover:border-slate-600 transition-colors shadow-inner"
              onClick={() => setDropdownOpen(!dropdownOpen)}
            >
              {/* 4. UPDATED CHIPS: Sophisticated translucent red instead of solid bright red */}
              {selectedPatients.map(id => (
                <span 
                  key={id} 
                  className="bg-[#ff4b4b]/10 border border-[#ff4b4b]/30 text-[#ff4b4b] text-[12px] font-mono px-2 py-1 rounded flex items-center gap-1 shadow-sm"
                  onClick={(e) => { e.stopPropagation(); togglePatient(id); }}
                >
                  {id} <X size={12} className="hover:text-red-200 transition-colors ml-0.5" />
                </span>
              ))}
              
              <div className="flex-1 min-w-[20px]"></div>
              
              <div className="flex items-center gap-1 text-slate-500 pr-1">
                {selectedPatients.length > 0 && (
                  <XCircle size={14} className="hover:text-slate-300 cursor-pointer mr-1 transition-colors" onClick={(e) => { e.stopPropagation(); /* Clear array logic */ }} />
                )}
                <ChevronDown size={16} />
              </div>
            </div>

            {/* The Dropdown Menu */}
            {dropdownOpen && (
              // 5. UPDATED MENU: Deep slate backgrounds
              <div className="absolute top-full left-0 w-full bg-slate-800 border border-slate-700 rounded-md mt-1 z-50 shadow-xl overflow-hidden py-1">
                 {mode === 'Compare patients' && <div className="px-3 py-1.5 text-[11px] uppercase tracking-wider font-bold text-slate-400 bg-slate-900 border-b border-slate-700">Select all</div>}
                 <div className="max-h-56 overflow-y-auto custom-scrollbar">
                   {availablePatients.map(p => (
                     <div
                       key={p.id}
                       // Subtler hover effect
                       className="px-4 py-2 text-[13px] font-mono text-slate-300 hover:bg-[#ff4b4b]/20 hover:text-[#ff4b4b] cursor-pointer transition-colors"
                       onClick={() => { togglePatient(p.id); if (mode === 'Single patient') setDropdownOpen(false); }}
                     >
                       {p.id}
                     </div>
                   ))}
                   {availablePatients.length === 0 && <div className="px-4 py-2 text-[13px] text-slate-500">No options</div>}
                 </div>
              </div>
            )}
          </div>

        </div>

        {/* What-If Checkbox (Anchored to bottom) */}
        <div className="p-4 border-t border-slate-800/60 bg-slate-900/50 mt-auto">
          <label className="flex items-start gap-2.5 cursor-pointer group">
            <div className="mt-0.5">
              <input 
                type="checkbox" 
                checked={showScenarios} 
                onChange={(e) => setShowScenarios(e.target.checked)} 
                className="accent-[#ff4b4b] w-3.5 h-3.5 rounded-sm cursor-pointer" 
              />
            </div>
            <div className="flex flex-col">
              <span className="text-[13px] font-semibold text-slate-300 group-hover:text-white transition-colors">
                Enable Scenario Toggles
              </span>
              <span className="text-[11px] text-slate-500 leading-tight mt-1">
                Unlock what-if simulation parameters.
              </span>
            </div>
          </label>
        </div>

      </div>
    </div>
  );
}
import { useStore } from '../store/useStore';
import { Menu, Info, X } from 'lucide-react'; // <-- ADD INFO & X HERE
import PatientCard from './PatientCard';
import SurvivalPlot from './SurvivalPlot';
import { useState } from 'react'; // <-- ADD THIS

export default function Dashboard() {
  const { selectedPatients, sidebarOpen, toggleSidebar } = useStore();
  const [showTalkTrack, setShowTalkTrack] = useState(false); // <-- ADD THIS STATE

  return (
    // 1. Tighter padding (p-3 md:p-5) and transparent background (inherits Deep Canvas from App.jsx)
    <main className="flex-1 p-3 md:p-5 overflow-y-auto overflow-x-hidden bg-transparent w-full relative">
      
      {sidebarOpen && (
        <div 
          className="md:hidden fixed inset-0 bg-black/50 z-40"
          onClick={toggleSidebar}
        />
      )}

      <div className="max-w-7xl mx-auto">
        
        <div className="flex items-start gap-3 md:gap-4 mb-5">
          {!sidebarOpen && (
            <button 
              onClick={toggleSidebar} 
              className="mt-1 md:mt-1.5 p-2 bg-[#1e2329] border border-slate-700 rounded-md text-slate-400 hover:text-white hover:bg-slate-700 transition-colors shadow-lg shrink-0"
            >
              <Menu size={20} />
            </button>
          )}
          <div>
            <div className="flex items-center gap-3 mb-1">
              <h1 className="text-xl sm:text-2xl font-bold text-white leading-snug tracking-tight">
                Mevreon NSCLC Stage-2 Demo — Multimodal Fusion → PFS/OS Forecast
              </h1>
              {/* NEW INFO BUTTON */}
              <button 
                onClick={() => setShowTalkTrack(true)}
                className="text-slate-500 hover:text-[#ff4b4b] transition-colors"
                title="View Talk Track Notes"
              >
                <Info size={20} />
              </button>
            </div>
            <p className="text-[13px] text-slate-400 mb-6 max-w-4xl leading-relaxed">
              Prototype on TCGA-LUAD style inputs. The demo value is end-to-end fusion (imaging + omics + mutations + clinical/biospecimen) and survival forecasting with evidence surfaced alongside the curves.
            </p>
          </div>
        </div>
        
        {selectedPatients.length === 0 ? (
          <div className="text-slate-500 p-8 text-center border border-dashed border-slate-800 rounded-lg text-sm bg-slate-900/30">
            Please select a patient from the sidebar.
          </div>
        ) : (
          // 2. Tighter gap between the left and right columns (gap-4 lg:gap-6)
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 lg:gap-6">
            
            <div className="xl:col-span-5 space-y-6">
              <h2 className="text-[15px] font-bold text-slate-200 mb-2 uppercase tracking-wider">Patient Card & Evidence</h2>
              {selectedPatients.map(id => (
                <PatientCard key={id} patientId={id} />
              ))}
            </div>

            <div className="xl:col-span-7 overflow-hidden w-full">
              <SurvivalPlot />
            </div>

          </div>
        )}
        
      {/* ... End of the Grid ... */}
        
        {/* NEW: Talk-Track Modal Overlay */}
        {showTalkTrack && (
          <div className="fixed inset-0 z-[100] bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="bg-slate-900 border border-slate-700 rounded-xl shadow-2xl w-full max-w-2xl overflow-hidden">
              <div className="flex justify-between items-center p-4 border-b border-slate-800 bg-slate-800/50">
                <h3 className="text-[15px] font-bold text-white tracking-tight uppercase">VC / Pharma Talk-Track Notes</h3>
                <button onClick={() => setShowTalkTrack(false)} className="text-slate-400 hover:text-white transition-colors">
                  <X size={18} />
                </button>
              </div>
              <div className="p-6">
                <ul className="list-disc pl-5 space-y-4 text-[14px] text-slate-300 leading-relaxed">
                  <li>The curves are a <strong>probabilistic forecast</strong> of progression and survival, conditioned on multimodal evidence.</li>
                  <li>The <strong>observed marker</strong> anchors the historical outcome; the model estimates the survival distribution, not a single point.</li>
                  <li>The evidence tabs show <em>why</em> a patient is high/medium/low risk (e.g., tumor burden + immune-cold signatures + driver mutations).</li>
                  <li>In production, this becomes a continuously improving model trained on larger longitudinal + treatment datasets; this demo validates the end-to-end pipeline and UI.</li>
                </ul>
                <div className="mt-8 text-right">
                  <button onClick={() => setShowTalkTrack(false)} className="bg-[#ff4b4b] hover:bg-red-500 text-white px-5 py-2 rounded-md text-[13px] font-bold transition-colors shadow-lg">
                    Close Notes
                  </button>
                </div>
              </div>
            </div>
          </div>
        )}

      </div>
    </main>
  );
}
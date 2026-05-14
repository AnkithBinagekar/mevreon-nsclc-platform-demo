import { useStore } from '../store/useStore';
import { Menu } from 'lucide-react';
import PatientCard from './PatientCard';
import SurvivalPlot from './SurvivalPlot';

export default function Dashboard() {
  const { selectedPatients, sidebarOpen, toggleSidebar } = useStore();

  return (
    <main className="flex-1 p-4 md:p-8 overflow-y-auto overflow-x-hidden bg-[#0f172a] w-full relative">
      
      {/* Mobile Overlay Backdrop (closes sidebar if you click outside on mobile) */}
      {sidebarOpen && (
        <div 
          className="md:hidden fixed inset-0 bg-black/50 z-40"
          onClick={toggleSidebar}
        />
      )}

      <div className="max-w-7xl mx-auto">
        
        {/* Streamlit Headers with Toggle Button */}
        <div className="flex items-start gap-3 md:gap-4 mb-6">
          {!sidebarOpen && (
            <button 
              onClick={toggleSidebar} 
              className="mt-1 md:mt-1.5 p-2 bg-[#1e2329] border border-slate-700 rounded-md text-slate-400 hover:text-white hover:bg-slate-700 transition-colors shadow-lg shrink-0"
            >
              <Menu size={20} />
            </button>
          )}
          <div>
            <h1 className="text-xl sm:text-2xl md:text-3xl font-bold mb-2 text-white leading-snug">
              Mevreon NSCLC Stage-2 Demo — Multimodal Fusion →<br className="hidden sm:block"/> PFS/OS Forecast
            </h1>
            <p className="text-xs sm:text-sm text-slate-400 mb-6 md:mb-10 max-w-4xl">
              Prototype on TCGA-LUAD style inputs. The demo value is end-to-end fusion (imaging + omics + mutations + clinical/biospecimen) and survival forecasting with evidence surfaced alongside the curves.
            </p>
          </div>
        </div>
        
        {selectedPatients.length === 0 ? (
          <div className="text-slate-500 p-8 text-center border border-dashed border-slate-700 rounded-lg text-sm">
            Please select a patient from the sidebar.
          </div>
        ) : (
          /* Responsive 2-Column Layout (Stacks on mobile, side-by-side on large desktop) */
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 lg:gap-10">
            
            {/* Left Column: Patient Card */}
            <div className="xl:col-span-5 space-y-8">
              <h2 className="text-lg md:text-xl font-bold text-white mb-2 md:mb-4">Patient card & evidence</h2>
              {selectedPatients.map(id => (
                <PatientCard key={id} patientId={id} />
              ))}
            </div>

            {/* Right Column: Forecast & Talk Track */}
            <div className="xl:col-span-7 overflow-hidden w-full">
              <SurvivalPlot />
            </div>

          </div>
        )}
        
      </div>
    </main>
  );
}
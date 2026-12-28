import { LogoIcon } from "./Icons";

export interface HeaderProps {
  activeTab: "single" | "saved";
  onSelectTab: (tab: "single" | "saved") => void;
}

export function Header({ activeTab, onSelectTab }: HeaderProps) {
  return (
    <header className="site-header">
      <div className="brand">
        <LogoIcon />
        <span className="brand-name">Resume Matcher</span>
      </div>
      <nav className="tab-nav" aria-label="Primary">
        <button
          type="button"
          className={`tab-button${activeTab === "single" ? " active" : ""}`}
          aria-current={activeTab === "single" ? "page" : undefined}
          onClick={() => onSelectTab("single")}
        >
          Match one job
        </button>
        <button
          type="button"
          className={`tab-button${activeTab === "saved" ? " active" : ""}`}
          aria-current={activeTab === "saved" ? "page" : undefined}
          onClick={() => onSelectTab("saved")}
        >
          Saved jobs
        </button>
      </nav>
    </header>
  );
}

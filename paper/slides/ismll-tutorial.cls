\NeedsTeXFormat{LaTeX2e}[2024-01-06]
\ProvidesClass{ismll-tutorial}[2021/06/09 package ismll-tutorial]

% region option processing -------------------------------------------------------------
\RequirePackage{xstring}
\RequirePackage{kvoptions}
\SetupKeyvalOptions{family=tutorial, prefix=tutorial@}

% declare options
\DeclareBoolOption{solution}
\DeclareStringOption[2cm]{margin}

% NOTE: delete all options only intended for local use
% SEE: https://tex.stackexchange.com/q/565236
\@expandtwoargs\@removeelement{solution}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{margin}\@classoptionslist\@classoptionslist

% forward remaining options to scrartcl
\DeclareDefaultOption{\PassOptionsToClass{\CurrentOption}{scrartcl}}
\ProcessKeyvalOptions*\relax

% starred version necessary due to cat code
% SEE: https://tex.stackexchange.com/questions/243591
\IfEndWith*{\jobname}{publish} {\tutorial@solutionfalse }{}
\IfEndWith*{\jobname}{solution}{\tutorial@solutiontrue  }{}
% endregion option processing ----------------------------------------------------------


% region requirements ------------------------------------------------------------------
\PassOptionsToClass{a4paper, 10pt, oneside}{scrartcl}
\LoadClass{scrartcl}

% first party packages
%

% third party packages
\PassOptionsToPackage{leqno}{amsmath}
% use hypertexnames=false to fix "destination with the same identifier"
% SEE: https://tex.stackexchange.com/a/282313
\RequirePackage[T1]{fontenc}
\RequirePackage[dvipsnames,svgnames,x11names]{xcolor}
\RequirePackage[hypertexnames=false]{hyperref}
\RequirePackage{geometry}
\RequirePackage[headsepline]{scrlayer-scrpage}
\RequirePackage{tikz}
\RequirePackage[most]{tcolorbox}
\RequirePackage{totpages}
\RequirePackage{placeins}
\RequirePackage{version}
\RequirePackage{totpages}
% load math tools for problem* environment
% When loading bold math, delcare hmmax and bmmax before !!!
\DeclareDocumentCommand{\hmmax}{}{0}
\DeclareDocumentCommand{\bmmax}{}{0}
\RequirePackage{bm}
\RequirePackage{mathtools}
\RequirePackage{relsize}
% endregion requirements ---------------------------------------------------------------


% region custom macros -----------------------------------------------------------------
\iftutorial@solution
	\PackageInfo{ismll-tutorial}{Including solutions}
	\newtcolorbox{solution}[1][]{%
		% Usage: \begin{solution}[<title>] ... \end{solution}
		breakable,
		fonttitle=\bfseries\Large,
		title={Solution.\if\relax\detokenize{#1}\relax\else\,(#1)\fi}
	}
\else
	\PackageInfo{ismll-tutorial}{Excluding solutions}
	\excludeversion{solution}
\fi

\DeclareBoldMathCommand{\bstar}{\ensuremath{\star}}

\NewDocumentEnvironment{problem}{s s o m}{%
	% begin code
	\IfBooleanTF{#1}{\IfBooleanTF{#2}
	{% two stars
		\renewcommand{\sectionformat}{%
			\thesection%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\autodot\enskip%
		}%
	}{% one star
		\renewcommand{\sectionformat}{%
			\thesection%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\autodot\enskip%
		}
	}%
	}{% zero stars
		\renewcommand{\sectionformat}{\thesection\autodot\enskip}
	}%
	%
	\section{\texorpdfstring{#4 \hfill \IfValueT{#3}{(#3 points)}}{}}%
	\label{ex: \arabic{section}}%
}{}

\NewDocumentEnvironment{subproblem}{s s o}{%
% begin code
	\IfBooleanTF{#1}{\IfBooleanTF{#2}%
	{% two stars
		\renewcommand{\subsectionformat}{%
			\thesubsection%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\autodot\enskip%
		}%
	}{% one star
		\renewcommand{\subsectionformat}{%
			\thesubsection%
			\texorpdfstring{\rlap{\ensuremath{^{\bstar}}}}{}%
			\autodot\enskip%
		}
	}}{% zero stars
		\renewcommand{\subsectionformat}{\thesubsection\autodot\enskip}
	}%
	%
	\subsection{\texorpdfstring{\IfValueT{#3}{[#3p]}}{}}%
	\label{ex: \arabic{section}\Alph{subsection}}%
}{\par}% adding \par made wrapfig work properly for some reason...
% endregion custom macros --------------------------------------------------------------


% region style options -----------------------------------------------------------------
\geometry{
	a4paper,
	rmargin=\tutorial@margin,
	lmargin=\tutorial@margin,
	bmargin=2cm,
	tmargin=2cm,
	head=24pt
}

% prevent line break after section
\RedeclareSectionCommand[afterskip=-1ex, font=\bfseries\sffamily]{subsection}

% Support alphabetical subsections
% SEE: https://tex.stackexchange.com/a/21135
\renewcommand{\thempfootnote}{(\roman{mpfootnote})}  % roman footnote in tcolorbox
\renewcommand{\thesection}{\arabic{section}}
\renewcommand{\thesubsection}{\Alph{subsection}}
\renewcommand{\p@subsection}{\thesection}

\NewDocumentCommand{\printlogos}{}{%
	\begin{tikzpicture}[remember picture, overlay]
	\node[anchor=north, opacity=0.3, inner sep=0cm, outer sep=0pt]
		at (current page.north){\includegraphics[height=2cm]{icons/uni-hildesheim-logo.pdf}};
	\end{tikzpicture}
}

% initialize variables
\title{}
\author{}
\date{}

% set header and footer
\setkomafont{pageheadfoot}{\small}

\ihead{\\\@subtitle\ -- \@date}
\chead{\@title \\ \@author \printlogos}
\ohead{\\ \thepage/\ref{TotPages}}

\ifoot{}
\cfoot{}
\ofoot{}
% endregion style options --------------------------------------------------------------

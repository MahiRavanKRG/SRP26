\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ismll-exam}[2021/06/09  package ismll-exam]


% region option processing -------------------------------------------------------------
\RequirePackage{xstring}
\RequirePackage{kvoptions}
\SetupKeyvalOptions{family=exam, prefix=exam@}

% declare switches
\newif\ifexam@draft
\newif\ifexam@print
\newif\ifexam@solution
\newif\ifexam@reserve
\let\exam@style=\relax%

\NewDocumentCommand{\set@examstyle}{m}{%
	\@ifundefined{exam@style}
		{\def\exam@style{#2}}
		{\PackageError{ismll-exam}{Option 'style' can only be set once}{}}
}

% declare options
\DeclareVoidOption{draft}{\set@examstyle{draft}}
\DeclareVoidOption{reserve}{\set@examstyle{reserve}}
\DeclareVoidOption{print}{\set@examstyle{print}}
\DeclareVoidOption{solution}{\set@examstyle{solution}}
\DeclareBoolOption[true]{extraBpage}
\DeclareComplementaryOption{noextraBpage}{extraBpage}
\DeclareStringOption[0]{reservepages}
\DeclareStringOption[0.5in]{margin}

% NOTE: delete all options only intended for local use
% SEE: https://tex.stackexchange.com/q/565236
\@expandtwoargs\@removeelement{draft}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{reserve}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{print}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{solution}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{extraBpage}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{noextraBpage}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{reservepages}\@classoptionslist\@classoptionslist
\@expandtwoargs\@removeelement{margin}\@classoptionslist\@classoptionslist

% execute user given options
\DeclareDefaultOption{\PassOptionsToClass{\CurrentOption}{scrartcl}}
\ProcessKeyvalOptions*\relax

% Overwrite style with \jobname if applicable, fallback: draft
% NOTE: starred version necessary due to cat code of \jobname
% SEE: https://tex.stackexchange.com/q/243591
\IfEndWith*{\jobname}{draft}   {\def\exam@style{draft}   }{}
\IfEndWith*{\jobname}{print}   {\def\exam@style{print}   }{}
\IfEndWith*{\jobname}{solution}{\def\exam@style{solution}}{}
\IfEndWith*{\jobname}{reserve} {\def\exam@style{reserve} }{}
\@ifundefined{exam@style}      {\def\exam@style{draft}   }{}
\IfEq{\exam@style}{draft}   {\exam@drafttrue}   {\exam@draftfalse}
\IfEq{\exam@style}{print}   {\exam@printtrue}   {\exam@printfalse}
\IfEq{\exam@style}{solution}{\exam@solutiontrue}{\exam@solutionfalse}
\IfEq{\exam@style}{reserve} {\exam@reservetrue} {\exam@reservefalse}
\PackageInfo{ismll-exam}{Using style option "\exam@style"}{}


\IfInteger{\exam@reservepages}{
	\ifnum\exam@reservepages<0
	\PackageError{ismll-exam}{Option "reservepages must be non-negative integer}{}
	\fi
}{
	\PackageError{ismll-exam}{Option "reservepages must be non-negative integer}{}
}
% endregion option processing ----------------------------------------------------------


% region requirements ------------------------------------------------------------------
\PassOptionsToClass{a4paper, 11pt, twoside, parskip=false}{scrartcl}
\LoadClass{scrartcl}

% third party packages
\RequirePackage[dvipsnames,svgnames,x11names]{xcolor}
\RequirePackage{geometry}
\RequirePackage{scrlayer-scrpage}
\RequirePackage{subcaption}
\RequirePackage{tikz}
\RequirePackage{pgf}
\RequirePackage{float}
\RequirePackage{totpages}
\RequirePackage[breakable, most]{tcolorbox}
\RequirePackage{version}
\RequirePackage{hyperref}
\RequirePackage[normalem]{ulem}
\RequirePackage{array, longtable, booktabs, arydshln}  %arraydashline needs to be loaded after these!
\RequirePackage{bm}
\RequirePackage[backend=biber]{biblatex}
\RequirePackage{enumitem}
% endregion requirements ---------------------------------------------------------------


% region custom macros -----------------------------------------------------------------
\NewDocumentCommand{\printlogos}{}{
	\begin{tikzpicture}[remember picture, overlay]
		\node[anchor=north, opacity=0.3, inner sep=0cm, outer sep=0pt]
			at (current page.north){\includegraphics[height=2cm]{icons/uni-hildesheim-logo.pdf}};
	\end{tikzpicture}
}

\NewDocumentCommand{\exam@answerbox}{}{
	% empty box over full page height available
	\begin{tcolorbox}[height fill,  colback=white, colframe=black]
	\end{tcolorbox}
}


\NewDocumentEnvironment{problem}{s O{--??--} m}{
% *: no answer-box.
	\subsection{\texorpdfstring{#3 \hfill \IfValueT{#2}{(#2 points)}}{}}%
}{% end code:
	\ifexam@print
		\IfBooleanF{#1}{\exam@answerbox}
		\clearpage
			\ifexam@extraBpage
			\ifnum\value{subsection}=2
				\exam@answerbox
				\clearpage
			\fi
		\fi
	\fi
}


\ifexam@solution
	\NewDocumentEnvironment{solution}{o}{%
		\begin{tcolorbox}[breakable, fonttitle=\bfseries\Large, title={Solution. \IfValueT{#1}{(#1)}}]%
	}{%
		\end{tcolorbox}%
	}
\else
	\excludeversion{solution}
\fi
% endregion custom macros --------------------------------------------------------------


% region style options -----------------------------------------------------------------
\geometry{
	a4paper,
	rmargin=\exam@margin,
	lmargin=\exam@margin,
	bmargin=\exam@margin,
	tmargin=2cm
}

% figure numbering
\DeclareCaptionSubType*[alph]{figure}
\renewcommand{\thesubfigure}{\thefigure\alph{subfigure}}

% list spacing
\setlist[enumerate]{itemsep=0mm}
\setlist[itemize]{itemsep=0mm}

% region sectioning --------------------------------------------------------------------
% Automatically insert `\label` with every `\section` and subsection
\let\oldsection\section
\RenewDocumentCommand{\section}{s o m}{%
\IfBooleanTF{#1}{% starred version -> no label
	\IfValueTF{#2}{% can't use star and short title together
		\PackageError{ismll-exam}{either \section*{title}, \section{title} or \section[short title]{title}}{}%
	}{\oldsection*{#3}}
}{% non-starred version
	\IfNoValueTF{#2}{\oldsection{#3}}{\oldsection[#2]{#3}}
	\label{ex: \arabic{section}}%
}
}

\renewcommand{\thesubsection}{\thesection\Alph{subsection}}
\let\oldsubsection\subsection
\RenewDocumentCommand{\subsection}{s o m}{%
\IfBooleanTF{#1}{% starred version -> no label
	\IfValueTF{#2}{% can't use star and short title together
		\PackageError{ismll-exam}{either \subsection*{title}, \subsection{title} or \subsection[short title]{title}}{}%
	}{\oldsubsection*{#3}}
}{% non-starred version
	\IfNoValueTF{#2}{\oldsubsection{#3}}{\oldsubsection[#2]{#3}}
	\label{ex: \arabic{section}\Alph{subsection}}%
}
}
% endregion sectioning -----------------------------------------------------------------

% region header/footer -----------------------------------------------------------------
% def. head and foot (co = center odd, le = left even, etc.)
\setkomafont{pageheadfoot}{\small}
\KOMAoptions{headsepline=true}

% set header
\lohead{\thedate}
\lehead{\thedate}
\cohead{\thetitle{} -- \thesubtitle{} \printlogos}
\cehead{\thetitle{} -- \thesubtitle{} \printlogos}
\rohead{\thepage/\ref{TotPages}}
\rehead{\thepage/\ref{TotPages}}

% empty footer
\lofoot{}\lefoot{}\cofoot{}
\cefoot{}\rofoot{}\refoot{}
% endregion header/footer --------------------------------------------------------------

% region title page --------------------------------------------------------------------
\let\oldmaketitle\maketitle
\ifexam@print
	\title{\thetitle}
	\subtitle{\thesubtitle}
	\author{\theauthor}
	\date{\thedate}
	\publishers{\thepublisher}
	\RenewDocumentCommand{\maketitle}{}{
	\begin{titlepage}
		\oldmaketitle
		\printlogo
		\printpoints
		\printdisclaimer
		\thispagestyle{empty}
	\end{titlepage}
	}
\fi
\ifexam@draft
	\RenewDocumentCommand{\maketitle}{}{
	\thispagestyle{empty}
	\printlogo
	\begin{center}
		{\Huge\bfseries\sffamily\thetitle}
		\smallskip
		\\{\bfseries\sffamily\thesubtitle}
		%\smallskip
		%\\{\Huge\bfseries\sffamily\color{red} DRAFT}
		\smallskip
		\\{\Large\thedate}
	\end{center}
	}
\fi
\ifexam@solution
	\RenewDocumentCommand{\maketitle}{}{
	\thispagestyle{empty}
	\printlogo
	\begin{center}
		{\Huge\bfseries\sffamily\thetitle}
		\smallskip
		\\{\bfseries\sffamily\thesubtitle}
		\smallskip
		\\{\Huge\bfseries\sffamily\color{red} SOLUTIONS}
		\smallskip
		\\{\Large\thedate}
	\end{center}
	}
\fi

\NewDocumentCommand{\printlogo}{}{
	\begin{tikzpicture}[remember picture, overlay]
		\node[anchor=north east, opacity=1.0, inner sep=1cm]
			at (current page.north east){\includegraphics[width=4cm]{icons/uni-hildesheim-logo.pdf}};
	\end{tikzpicture}
}

\NewDocumentCommand{\printpoints}{}{
	\begin{table}[H]
	\centering\Large
%	\setlength\tabcolsep{0.5cm}
	\renewcommand{\arraystretch}{2} % temporary increase vertical space
	\begin{tabular}{lp{5cm} |>{\hspace{0.75cm}} r @{\hspace{1.5cm}}  c @{\hspace{1.5cm}} l  <{\hspace{0.75cm}}| l r}
		\bfseries Problem && \bfseries A & \bfseries B & \bfseries C & $\bm\Sigma$&  \\
		\midrule
		\multicolumn{2}{l|}{\ref{ex: 1}. \nameref{ex: 1}} &&&&& /10 \\\hdashline
		\multicolumn{2}{l|}{\ref{ex: 2}. \nameref{ex: 2}} &&&&& /10 \\\hdashline
		\multicolumn{2}{l|}{\ref{ex: 3}. \nameref{ex: 3}} &&&&& /10 \\\hdashline
		\multicolumn{2}{l|}{\ref{ex: 4}. \nameref{ex: 4}} &&&&&/10 \\
		\midrule
		First Name: &\multicolumn{3}{l|}{\uline{\hfill}} & \multicolumn{2}{|l}{Bonus:}  & /04 \\
		Last Name:  &\multicolumn{3}{l|}{\uline{\hfill}} & \multicolumn{2}{|l}{Total:}  & /40 \\ \cline{5-7}
		Matrikel:   &\multicolumn{3}{l|}{\uline{\hfill}} & \multicolumn{3}{|l|}{Grade:} \\ \cline{5-7}
	\end{tabular}
	\end{table}
}

\NewDocumentCommand{\printdisclaimer}{}{%
	\section*{Note:}
	\begin{large}
	\begin{itemize}
		\item Time: 120 minutes
		\item No electronic devices besides scientific calculators and clocks are allowed!
		\item Write with a \textbf{non-erasable pen}, do not use \textbf{\color{Crimson}red color}!
		\item There are 2 reserve pages at the end. Ask for extra paper if you need it.
	\end{itemize}
	\end{large}
}
% endregion title page -----------------------------------------------------------------

% region reserve pages -----------------------------------------------------------------
\NewDocumentCommand{\exam@reservepage}{}{
	\oldsection*{Reserve Page -- clearly indicate which problem you are working on!}%
	\begin{tcolorbox}[height fill,  colback=white, colframe=black]%
	%
	\end{tcolorbox}
}

% blank page -- no content except header
\NewDocumentCommand{\exam@blankpage}{}{
	\ifexam@print
	\clearpage % clear previous page
	\begin{center}\huge
	This page is intentionally left empty.
	\end{center}
	\clearpage % clear the new page
	\fi
}

\IfStrEqCase{\exam@style}{%
	% uses `provide` or `declare` based on flag variable
	{draft}{%
		\let\reservepage\relax%
		\let\blankpage\relax%
	}{solution}{%
		\let\reservepage\relax%
		\let\blankpage\relax%
	}{print}{%
		\def\reservepage\exam@reservepage%
		\def\blankpage\exam@blankpage%
	}{reserve}{%
		\def\reservepage\exam@reservepage%
		\def\blankpage\exam@blankpage%
}}[\PackageError{ismll-exam}{option \exam@style unknown}{}]

% when printing reserve pages terminate early
\ifexam@reserve\AtBeginDocument{
	\exam@reservepage
	\exam@reservepage
	\end{document}
}\fi

\ifexam@print\AtEndDocument{
	\exam@reservepage
	\exam@reservepage
}\fi
% endregion reserve pages --------------------------------------------------------------
% endregion style options --------------------------------------------------------------

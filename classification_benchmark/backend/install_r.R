args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[[1]],mustWork=TRUE)
check_only <- length(args)>=2 && args[[2]]=="--check-only"
library_dir <- file.path(root,"runtime","R_library")
dir.create(library_dir,recursive=TRUE,showWarnings=FALSE)
.libPaths(c(library_dir,.libPaths()))
manifest <- read.delim(file.path(root,"environment","R_SOURCES.tsv"),stringsAsFactors=FALSE)
descriptions <- list()
for(i in seq_len(nrow(manifest))) {
  archive <- file.path(root,manifest$file[[i]])
  listing <- untar(archive,list=TRUE)
  entry <- listing[grepl("^[^/]+/DESCRIPTION$",listing)]
  if(length(entry)!=1) stop("Invalid DESCRIPTION member: ",archive)
  temporary <- tempfile("description-");dir.create(temporary)
  untar(archive,files=entry,exdir=temporary)
  descriptions[[manifest$package[[i]]]] <- read.dcf(file.path(temporary,entry))[1,]
  unlink(temporary,recursive=TRUE)
}
dependencies <- function(description) {
  fields <- intersect(c("Depends","Imports","LinkingTo"),names(description))
  if(length(fields)==0)return(character())
  names <- trimws(unlist(strsplit(paste(description[fields],collapse=","),",")))
  unique(sub("[[:space:]]*\\(.*$","",names))
}
base_names <- rownames(installed.packages(priority="base"))
pending <- manifest$package
completed <- character()
while(length(pending)>0) {
  progress <- FALSE
  for(package in pending) {
    needed <- setdiff(dependencies(descriptions[[package]]),c("R",base_names))
    unknown <- setdiff(needed,c(manifest$package,base_names))
    if(length(unknown))stop("Unbundled dependencies for ",package,": ",paste(unknown,collapse=","))
    if(any(needed %in% pending))next
    i <- match(package,manifest$package)
    expected <- manifest$version[[i]]
    expected_identity <- as.character(package_version(expected))
    installed <- tryCatch(as.character(packageVersion(package,lib.loc=library_dir)),error=function(e)NA_character_)
    if(!check_only && (is.na(installed)||installed!=expected_identity)) {
      message("Installing ",package," ",expected)
      archive <- file.path(root,manifest$file[[i]])
      command <- c("CMD","INSTALL","--no-multiarch","--no-docs","--no-html","--no-lock",paste0("--library=",shQuote(library_dir)),shQuote(archive))
      code <- system2(file.path(R.home("bin"),"R"),command)
      if(code!=0)stop("R source installation failed: ",package)
    }
    if(!check_only && as.character(packageVersion(package,lib.loc=library_dir))!=expected_identity)stop("Installed version differs: ",package)
    pending <- setdiff(pending,package);completed <- c(completed,package);progress <- TRUE
  }
  if(!progress)stop("Unresolved R dependency cycle: ",paste(pending,collapse=","))
}
if(check_only) {
  message("R source dependency closure and installation order verified: ",length(completed)," packages")
  quit(status=0)
}
library(ODRF);library(jsonlite)
write_json(list(R=R.version.string,source_install_order=completed,packages=setNames(as.list(manifest$version),manifest$package),
                all_requested_versions_installed=TRUE),file.path(root,"runtime","R_INSTALL_RECEIPT.json"),auto_unbox=TRUE,pretty=TRUE)

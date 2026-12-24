//! SemVer version parsing and selection for installed releases.

use std::fmt;

use semver::Version;

/// A validated release version, always without a leading `v`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReleaseVersion(Version);

impl ReleaseVersion {
    /// Parses `1.0.5`, `v1.0.5`, `1.1.0-rc.2`, etc. Rejects anything that is not
    /// a full SemVer version (so it can never escape a version directory).
    pub fn parse(input: &str) -> Result<Self, String> {
        let trimmed = input.trim();
        let without_v = trimmed.strip_prefix('v').unwrap_or(trimmed);
        let inner = Version::parse(without_v).map_err(|e| {
            format!("invalid version `{input}`: {e} (expected e.g. 1.0.5 or 1.1.0-rc.2)")
        })?;
        Ok(Self(inner))
    }

    pub fn as_str(&self) -> String {
        self.0.to_string()
    }

    /// True for a normal release, false for pre-releases such as `1.1.0-rc.2`.
    pub fn is_stable(&self) -> bool {
        self.0.pre.is_empty()
    }
}

impl fmt::Display for ReleaseVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// Sorts versions in ascending SemVer order (pre-releases sort before their release).
pub fn sort_versions(versions: &mut [ReleaseVersion]) {
    versions.sort();
}

/// Highest stable version, ignoring pre-releases.
pub fn highest_stable(versions: &[ReleaseVersion]) -> Option<ReleaseVersion> {
    versions.iter().filter(|v| v.is_stable()).max().cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(s: &str) -> ReleaseVersion {
        ReleaseVersion::parse(s).unwrap()
    }

    #[test]
    fn parse_accepts_optional_v_and_prerelease() {
        assert_eq!(v("1.0.5").as_str(), "1.0.5");
        assert_eq!(v("v1.0.5").as_str(), "1.0.5");
        assert_eq!(v("1.1.0-rc.2").as_str(), "1.1.0-rc.2");
        assert_eq!(v(" v2.0.0+build.9 ").as_str(), "2.0.0+build.9");
    }

    #[test]
    fn parse_rejects_bad_versions() {
        for bad in ["", "1.0", "latest", "../1.0.5", "1.0.5/../../x", "1.0.5;rm"] {
            assert!(ReleaseVersion::parse(bad).is_err(), "accepted `{bad}`");
        }
    }

    #[test]
    fn semver_ordering_puts_prereleases_below_releases() {
        let mut versions = vec![
            v("1.1.0"),
            v("1.0.10"),
            v("1.1.0-rc.2"),
            v("1.0.5"),
            v("1.1.0-rc.10"),
            v("1.1.0-beta.1"),
        ];
        sort_versions(&mut versions);
        let got: Vec<String> = versions.iter().map(ReleaseVersion::as_str).collect();
        assert_eq!(
            got,
            [
                "1.0.5",
                "1.0.10",
                "1.1.0-beta.1",
                "1.1.0-rc.2",
                "1.1.0-rc.10",
                "1.1.0"
            ]
        );
    }

    #[test]
    fn highest_stable_ignores_prereleases() {
        assert_eq!(
            highest_stable(&[v("1.0.5"), v("1.1.0-rc.2")]),
            Some(v("1.0.5"))
        );
        assert_eq!(
            highest_stable(&[v("1.0.5"), v("1.0.10"), v("1.1.0-rc.2")]),
            Some(v("1.0.10"))
        );
        assert_eq!(highest_stable(&[v("1.1.0-rc.2")]), None);
        assert_eq!(highest_stable(&[]), None);
    }
}

//! Virtual folder hierarchy for organizing project Assets and Outputs in the workspace tree.

use super::{ProjectError, new_uuid_v4};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

/// Identifies which organizable workspace section a virtual folder or entry belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TreeSectionKind {
    Assets,
    Outputs,
}

impl TreeSectionKind {
    pub fn label(self) -> &'static str {
        match self {
            TreeSectionKind::Assets => "Assets",
            TreeSectionKind::Outputs => "Outputs",
        }
    }
}

pub const SECTION_ROOT_KEY: &str = "";

/// A virtual folder inside either the Assets or Outputs section of a project.
/// Stored purely in `project.json` so moving/renaming never breaks references or file locks
/// and empty folders survive `.ligma-bundle` export/import.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualFolder {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub collapsed: bool,
}

impl Default for VirtualFolder {
    fn default() -> Self {
        Self {
            id: new_uuid_v4(),
            name: "New Folder".to_owned(),
            collapsed: false,
        }
    }
}

/// An ordered child entry inside a virtual folder or section root.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OrganizedEntry {
    Folder {
        id: String,
    },
    /// For Assets: project-relative path (e.g. `"assets/cat.png"`).
    /// For Outputs: `OutputRecord::id` (UUID) when tracked, or relative path fallback for untracked files.
    Item {
        key: String,
    },
}

/// Stores recursive virtual folders, custom sibling order, and display-name overrides
/// for one workspace section (`assets_tree` or `outputs_tree`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SectionTree {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub folders: Vec<VirtualFolder>,
    /// Single source of truth for both folder nesting and custom sibling order.
    /// Key `""` (`SECTION_ROOT_KEY`) = section root; key `<folder_id>` = children of that folder.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub children: BTreeMap<String, Vec<OrganizedEntry>>,
    /// Optional user display names keyed by item key (used for Assets and untracked outputs).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub display_names: BTreeMap<String, String>,
}

impl SectionTree {
    pub fn is_empty(&self) -> bool {
        self.folders.is_empty() && self.children.is_empty() && self.display_names.is_empty()
    }

    pub fn folder(&self, id: &str) -> Option<&VirtualFolder> {
        self.folders.iter().find(|f| f.id == id)
    }

    pub fn folder_mut(&mut self, id: &str) -> Option<&mut VirtualFolder> {
        self.folders.iter_mut().find(|f| f.id == id)
    }

    /// Returns all root-level folders in display order (including any orphan folders not nested
    /// under another folder).
    pub fn root_folders(&self) -> Vec<&VirtualFolder> {
        let mut out = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        if let Some(root_entries) = self.children.get(SECTION_ROOT_KEY) {
            for e in root_entries {
                if let OrganizedEntry::Folder { id } = e
                    && let Some(f) = self.folder(id)
                    && seen.insert(f.id.as_str())
                {
                    out.push(f);
                }
            }
        }
        for f in &self.folders {
            let entry = OrganizedEntry::Folder { id: f.id.clone() };
            if self.parent_of_entry(&entry).is_none() && seen.insert(f.id.as_str()) {
                out.push(f);
            }
        }
        out
    }

    /// Returns all folders in depth-first display order alongside their nesting depth (`0` = root).
    pub fn ordered_folders_with_depth(&self) -> Vec<(&VirtualFolder, usize)> {
        let mut out = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        fn walk<'a>(
            tree: &'a SectionTree,
            container_key: &str,
            depth: usize,
            seen: &mut HashSet<&'a str>,
            out: &mut Vec<(&'a VirtualFolder, usize)>,
        ) {
            if let Some(entries) = tree.children.get(container_key) {
                for e in entries {
                    if let OrganizedEntry::Folder { id } = e
                        && let Some(f) = tree.folder(id)
                        && seen.insert(f.id.as_str())
                    {
                        out.push((f, depth));
                        walk(tree, &f.id, depth + 1, seen, out);
                    }
                }
            }
        }
        walk(self, SECTION_ROOT_KEY, 0, &mut seen, &mut out);
        for f in &self.folders {
            if seen.insert(f.id.as_str()) {
                out.push((f, 0));
                walk(self, &f.id, 1, &mut seen, &mut out);
            }
        }
        out
    }

    /// Returns `Some(parent_folder_id)` if `entry` is currently nested inside a folder,
    /// or `None` if it is at the section root (or not present).
    pub fn parent_of_entry(&self, entry: &OrganizedEntry) -> Option<String> {
        for (parent_key, list) in &self.children {
            if list.contains(entry) {
                return if parent_key.is_empty() {
                    None
                } else {
                    Some(parent_key.clone())
                };
            }
        }
        None
    }

    /// Returns `true` if `candidate_descendant` equals `ancestor_id` or is nested inside it.
    pub fn is_same_or_descendant(&self, ancestor_id: &str, candidate_descendant: &str) -> bool {
        if ancestor_id == candidate_descendant {
            return true;
        }
        let mut stack = vec![ancestor_id.to_owned()];
        let mut visited: HashSet<String> = HashSet::new();
        while let Some(cur) = stack.pop() {
            if !visited.insert(cur.clone()) {
                continue;
            }
            if let Some(entries) = self.children.get(&cur) {
                for entry in entries {
                    if let OrganizedEntry::Folder { id } = entry {
                        if id == candidate_descendant {
                            return true;
                        }
                        stack.push(id.clone());
                    }
                }
            }
        }
        false
    }

    pub fn has_subfolders(&self, folder_id: &str) -> bool {
        self.children.get(folder_id).is_some_and(|list| {
            list.iter()
                .any(|e| matches!(e, OrganizedEntry::Folder { .. }))
        })
    }

    fn unique_folder_name_in_parent(&self, parent_key: &str, base_name: &str) -> String {
        let trimmed = base_name.trim();
        let base = if trimmed.is_empty() {
            "New Folder"
        } else {
            trimmed
        };
        let sibling_names: HashSet<String> = self
            .children
            .get(parent_key)
            .into_iter()
            .flatten()
            .filter_map(|e| match e {
                OrganizedEntry::Folder { id } => {
                    self.folder(id).map(|f| f.name.to_ascii_lowercase())
                }
                OrganizedEntry::Item { .. } => None,
            })
            .collect();
        if !sibling_names.contains(&base.to_ascii_lowercase()) {
            return base.to_owned();
        }
        for n in 2..100_000 {
            let candidate = format!("{base} {n}");
            if !sibling_names.contains(&candidate.to_ascii_lowercase()) {
                return candidate;
            }
        }
        format!("{base} {}", &new_uuid_v4()[..6])
    }

    /// Creates a new folder under `parent_id` (`None` = section root), inserts it at the top
    /// of its parent's child list (after any existing folders? or at index 0 — inserting at the
    /// end of existing sibling folders puts folders cleanly grouped at the top when created!),
    /// and returns its immutable UUID.
    pub fn create_folder(&mut self, parent_id: Option<&str>, base_name: &str) -> String {
        let sanitized_base: String = base_name
            .chars()
            .filter(|c| *c != '/' && *c != '\\' && *c != '\0')
            .collect();
        let clean_base = if sanitized_base.trim().is_empty() {
            "New Folder"
        } else {
            sanitized_base.trim()
        };
        let parent_key = parent_id
            .filter(|pid| self.folder(pid).is_some())
            .unwrap_or(SECTION_ROOT_KEY)
            .to_owned();
        if !parent_key.is_empty()
            && let Some(parent_folder) = self.folder_mut(&parent_key)
        {
            parent_folder.collapsed = false;
        }
        let name = self.unique_folder_name_in_parent(&parent_key, clean_base);
        let id = loop {
            let cand = new_uuid_v4();
            if self.folder(&cand).is_none() {
                break cand;
            }
        };
        self.folders.push(VirtualFolder {
            id: id.clone(),
            name,
            collapsed: false,
        });
        let siblings = self.children.entry(parent_key).or_default();
        // Place new folders right after any leading sibling folders so newly created folders
        // are immediately visible at the top of the container without scrolling past 100 items.
        let insert_pos = siblings
            .iter()
            .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
            .count();
        siblings.insert(insert_pos, OrganizedEntry::Folder { id: id.clone() });
        self.children.entry(id.clone()).or_default();
        id
    }

    /// Renames `folder_id`, rejecting empty names or duplicate sibling folder names (case-insensitive).
    pub fn rename_folder(&mut self, folder_id: &str, new_name: &str) -> Result<String, String> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Err("Folder name cannot be empty.".to_owned());
        }
        if trimmed.contains('/') || trimmed.contains('\\') || trimmed.contains('\0') {
            return Err("Folder name cannot contain path separators.".to_owned());
        }
        if self.folder(folder_id).is_none() {
            return Err("Folder not found.".to_owned());
        }
        let parent_key = self
            .parent_of_entry(&OrganizedEntry::Folder {
                id: folder_id.to_owned(),
            })
            .unwrap_or_default();
        let conflict = self
            .children
            .get(&parent_key)
            .into_iter()
            .flatten()
            .filter_map(|e| match e {
                OrganizedEntry::Folder { id } if id != folder_id => self.folder(id),
                _ => None,
            })
            .any(|f| f.name.eq_ignore_ascii_case(trimmed));
        if conflict {
            return Err(format!(
                "A folder named \"{trimmed}\" already exists in this location."
            ));
        }
        if let Some(f) = self.folder_mut(folder_id) {
            f.name = trimmed.to_owned();
        }
        Ok(trimmed.to_owned())
    }

    pub fn set_folder_collapsed(&mut self, folder_id: &str, collapsed: bool) -> bool {
        if let Some(f) = self.folder_mut(folder_id)
            && f.collapsed != collapsed
        {
            f.collapsed = collapsed;
            return true;
        }
        false
    }

    /// Expands or collapses all folders in the section (or within `subtree_root`).
    pub fn set_all_folders_collapsed(
        &mut self,
        subtree_root: Option<&str>,
        collapsed: bool,
    ) -> bool {
        let mut target_ids: HashSet<String> = HashSet::new();
        if let Some(root_id) = subtree_root {
            let mut stack = vec![root_id.to_owned()];
            while let Some(cur) = stack.pop() {
                if !target_ids.insert(cur.clone()) {
                    continue;
                }
                if let Some(entries) = self.children.get(&cur) {
                    for e in entries {
                        if let OrganizedEntry::Folder { id } = e {
                            stack.push(id.clone());
                        }
                    }
                }
            }
        } else {
            for f in &self.folders {
                target_ids.insert(f.id.clone());
            }
        }
        let mut changed = false;
        for f in &mut self.folders {
            if target_ids.contains(&f.id) && f.collapsed != collapsed {
                f.collapsed = collapsed;
                changed = true;
            }
        }
        changed
    }

    /// Inserts an item key into `folder_id` (`None` = section root) if not already placed,
    /// expanding the target folder so the newly placed item is immediately visible.
    pub fn insert_item_in_folder(&mut self, key: String, folder_id: Option<&str>, at_top: bool) {
        self.insert_item_in_folder_inner(key, folder_id, at_top, true);
    }

    /// Same as `insert_item_in_folder`, but preserves the target folder's collapsed state
    /// (used when automated batch outputs stream into a selected output folder).
    pub fn insert_item_in_folder_quiet(
        &mut self,
        key: String,
        folder_id: Option<&str>,
        at_top: bool,
    ) {
        self.insert_item_in_folder_inner(key, folder_id, at_top, false);
    }

    fn insert_item_in_folder_inner(
        &mut self,
        key: String,
        folder_id: Option<&str>,
        at_top: bool,
        expand_target: bool,
    ) {
        let entry = OrganizedEntry::Item { key };
        // Remove any prior occurrence to guarantee uniqueness.
        for list in self.children.values_mut() {
            list.retain(|e| e != &entry);
        }
        let parent_key = folder_id
            .filter(|fid| self.folder(fid).is_some())
            .unwrap_or(SECTION_ROOT_KEY)
            .to_owned();
        if expand_target
            && !parent_key.is_empty()
            && let Some(f) = self.folder_mut(&parent_key)
        {
            f.collapsed = false;
        }
        let list = self.children.entry(parent_key).or_default();
        if at_top {
            let pos = list
                .iter()
                .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
                .count();
            list.insert(pos, entry);
        } else {
            list.push(entry);
        }
    }

    /// Removes an item key from the tree and clears any display-name override for it.
    pub fn remove_item(&mut self, key: &str) {
        let target = OrganizedEntry::Item {
            key: key.to_owned(),
        };
        for list in self.children.values_mut() {
            list.retain(|e| e != &target);
        }
        self.display_names.remove(key);
    }

    /// Moves `entry` into `target_parent` (`None` = section root) at `target_index`
    /// (`None` = append to end). Rejects dropping a folder into itself or a descendant.
    pub fn move_entry(
        &mut self,
        entry: OrganizedEntry,
        target_parent: Option<&str>,
        target_index: Option<usize>,
    ) -> Result<(), String> {
        let dest_key = match target_parent {
            Some(pid) if !pid.is_empty() => {
                if self.folder(pid).is_none() {
                    return Err("Target folder no longer exists.".to_owned());
                }
                pid.to_owned()
            }
            _ => SECTION_ROOT_KEY.to_owned(),
        };
        if let OrganizedEntry::Folder { id: moving_id } = &entry {
            if self.folder(moving_id).is_none() {
                return Err("Folder no longer exists.".to_owned());
            }
            if !dest_key.is_empty() && self.is_same_or_descendant(moving_id, &dest_key) {
                return Err("Cannot move a folder into itself or one of its subfolders.".to_owned());
            }
            let current_parent = self.parent_of_entry(&entry).unwrap_or_default();
            if current_parent != dest_key
                && let Some(moving_name) = self.folder(moving_id).map(|f| f.name.clone())
            {
                let unique = self.unique_folder_name_in_parent(&dest_key, &moving_name);
                if unique != moving_name
                    && let Some(f) = self.folder_mut(moving_id)
                {
                    f.name = unique;
                }
            }
        }

        // Remove from current parent, adjusting `target_index` if moving within the same container.
        let mut adjusted_idx = target_index;
        for (pk, list) in &mut self.children {
            if let Some(old_pos) = list.iter().position(|e| e == &entry) {
                list.remove(old_pos);
                if pk == &dest_key
                    && let Some(idx) = adjusted_idx
                    && old_pos < idx
                {
                    adjusted_idx = Some(idx.saturating_sub(1));
                }
                break;
            }
        }

        if !dest_key.is_empty()
            && let Some(f) = self.folder_mut(&dest_key)
        {
            f.collapsed = false;
        }
        let dest_list = self.children.entry(dest_key).or_default();
        let insert_at = adjusted_idx.unwrap_or(dest_list.len()).min(dest_list.len());
        dest_list.insert(insert_at, entry);
        Ok(())
    }

    /// Moves `entry` immediately before (`after == false`) or after (`after == true`) `anchor`
    /// inside `anchor`'s parent container.
    pub fn move_entry_relative(
        &mut self,
        entry: OrganizedEntry,
        anchor: &OrganizedEntry,
        after: bool,
    ) -> Result<(), String> {
        if &entry == anchor {
            return Ok(());
        }
        let Some(parent_key) = self.parent_of_entry(anchor) else {
            return Err("Drop target no longer exists.".to_owned());
        };
        let Some(anchor_idx) = self
            .children
            .get(&parent_key)
            .and_then(|list| list.iter().position(|e| e == anchor))
        else {
            return Err("Drop target no longer exists.".to_owned());
        };
        let desired_idx = if after { anchor_idx + 1 } else { anchor_idx };
        let parent_opt = (!parent_key.is_empty()).then_some(parent_key.as_str());
        self.move_entry(entry, parent_opt, Some(desired_idx))
    }

    /// Moves `entry` up (`delta < 0`) or down (`delta > 0`) by 1 slot within its parent container.
    pub fn reorder_sibling(&mut self, entry: &OrganizedEntry, delta: isize) -> bool {
        if delta == 0 {
            return false;
        }
        let parent_key = self.parent_of_entry(entry).unwrap_or_default();
        let Some(list) = self.children.get_mut(&parent_key) else {
            return false;
        };
        let Some(pos) = list.iter().position(|e| e == entry) else {
            return false;
        };
        let target = if delta < 0 {
            pos.saturating_sub(delta.unsigned_abs())
        } else {
            (pos + delta as usize).min(list.len().saturating_sub(1))
        };
        if target == pos {
            return false;
        }
        let moved = list.remove(pos);
        list.insert(target, moved);
        true
    }

    /// Recursively collects all descendant `Item` keys under `folder_id` in DFS order.
    pub fn collect_descendant_items(&self, folder_id: &str) -> Vec<String> {
        let mut items = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        fn walk(
            tree: &SectionTree,
            cur: &str,
            visited: &mut HashSet<String>,
            out: &mut Vec<String>,
        ) {
            if !visited.insert(cur.to_owned()) {
                return;
            }
            if let Some(entries) = tree.children.get(cur) {
                for entry in entries {
                    match entry {
                        OrganizedEntry::Item { key } => out.push(key.clone()),
                        OrganizedEntry::Folder { id } => walk(tree, id, visited, out),
                    }
                }
            }
        }
        walk(self, folder_id, &mut visited, &mut items);
        items
    }

    /// Recursively collects all descendant folder IDs under `folder_id` (including `folder_id`).
    pub fn collect_descendant_folders(&self, folder_id: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        fn walk(
            tree: &SectionTree,
            cur: &str,
            visited: &mut HashSet<String>,
            out: &mut Vec<String>,
        ) {
            if !visited.insert(cur.to_owned()) {
                return;
            }
            out.push(cur.to_owned());
            if let Some(entries) = tree.children.get(cur) {
                for entry in entries {
                    if let OrganizedEntry::Folder { id } = entry {
                        walk(tree, id, visited, out);
                    }
                }
            }
        }
        walk(self, folder_id, &mut visited, &mut out);
        out
    }

    /// Removes `folder_id` and splices its direct children into its parent at its former slot.
    pub fn delete_folder_keep_contents(&mut self, folder_id: &str) -> bool {
        if self.folder(folder_id).is_none() {
            return false;
        }
        let children_to_lift = self.children.remove(folder_id).unwrap_or_default();
        let target_entry = OrganizedEntry::Folder {
            id: folder_id.to_owned(),
        };
        let parent_key = self.parent_of_entry(&target_entry).unwrap_or_default();
        // Disambiguate any lifted child folder whose name collides with a sibling in `parent_key`.
        for child in &children_to_lift {
            if let OrganizedEntry::Folder { id: cid } = child
                && let Some(cname) = self.folder(cid).map(|f| f.name.clone())
            {
                let unique = self.unique_folder_name_in_parent(&parent_key, &cname);
                if unique != cname
                    && let Some(f) = self.folder_mut(cid)
                {
                    f.name = unique;
                }
            }
        }
        let parent_list = self.children.entry(parent_key).or_default();
        if let Some(pos) = parent_list.iter().position(|e| e == &target_entry) {
            parent_list.remove(pos);
            for (offset, child) in children_to_lift.into_iter().enumerate() {
                parent_list.insert(pos + offset, child);
            }
        } else {
            parent_list.extend(children_to_lift);
        }
        self.folders.retain(|f| f.id != folder_id);
        true
    }

    /// Removes `folder_id` and all nested subfolders/item entries inside it, returning every
    /// descendant item key so the caller can permanently delete those files/records too.
    pub fn delete_folder_and_descendants(&mut self, folder_id: &str) -> Vec<String> {
        if self.folder(folder_id).is_none() {
            return Vec::new();
        }
        let removed_items = self.collect_descendant_items(folder_id);
        let removed_folders: HashSet<String> = self
            .collect_descendant_folders(folder_id)
            .into_iter()
            .collect();
        let target_entry = OrganizedEntry::Folder {
            id: folder_id.to_owned(),
        };
        for list in self.children.values_mut() {
            list.retain(|e| e != &target_entry);
        }
        for fid in &removed_folders {
            self.children.remove(fid);
        }
        self.folders.retain(|f| !removed_folders.contains(&f.id));
        for key in &removed_items {
            self.display_names.remove(key);
        }
        removed_items
    }

    /// Reconciles `self` in-place against the authoritative list of `valid_items` (in default
    /// display order): removes stale items/dangling folders, breaks any cycles, ensures every
    /// folder is reachable from root, and places newly discovered items at root.
    pub fn reconcile(&mut self, valid_items: &[String], insert_new_at_top: bool) {
        let next = self.effective_children(valid_items, insert_new_at_top);
        let valid_set: HashSet<&str> = valid_items.iter().map(String::as_str).collect();
        self.display_names
            .retain(|k, v| valid_set.contains(k.as_str()) && !v.trim().is_empty());
        self.children = next;
    }

    /// Pure non-mutating view of reconciled `children` suitable for rendering `view(&State)`.
    /// Guarantees every valid item and every folder appears at most once, with no cycles.
    pub fn effective_children(
        &self,
        valid_items: &[String],
        insert_new_at_top: bool,
    ) -> BTreeMap<String, Vec<OrganizedEntry>> {
        let valid_item_set: HashSet<&str> = valid_items.iter().map(String::as_str).collect();
        let folder_ids: HashSet<&str> = self.folders.iter().map(|f| f.id.as_str()).collect();
        let mut out: BTreeMap<String, Vec<OrganizedEntry>> = BTreeMap::new();
        let mut seen_folders: HashSet<String> = HashSet::new();
        let mut seen_items: HashSet<String> = HashSet::new();

        fn visit_container(
            tree: &SectionTree,
            container_key: &str,
            valid_item_set: &HashSet<&str>,
            folder_ids: &HashSet<&str>,
            seen_folders: &mut HashSet<String>,
            seen_items: &mut HashSet<String>,
            out: &mut BTreeMap<String, Vec<OrganizedEntry>>,
        ) {
            let mut clean = Vec::new();
            let raw = tree
                .children
                .get(container_key)
                .cloned()
                .unwrap_or_default();
            let mut child_folders_to_visit = Vec::new();
            for entry in raw {
                match entry {
                    OrganizedEntry::Folder { id } => {
                        if folder_ids.contains(id.as_str()) && seen_folders.insert(id.clone()) {
                            clean.push(OrganizedEntry::Folder { id: id.clone() });
                            child_folders_to_visit.push(id);
                        }
                    }
                    OrganizedEntry::Item { key } => {
                        if valid_item_set.contains(key.as_str()) && seen_items.insert(key.clone()) {
                            clean.push(OrganizedEntry::Item { key });
                        }
                    }
                }
            }
            out.insert(container_key.to_owned(), clean);
            for fid in child_folders_to_visit {
                visit_container(
                    tree,
                    &fid,
                    valid_item_set,
                    folder_ids,
                    seen_folders,
                    seen_items,
                    out,
                );
            }
        }

        visit_container(
            self,
            SECTION_ROOT_KEY,
            &valid_item_set,
            &folder_ids,
            &mut seen_folders,
            &mut seen_items,
            &mut out,
        );

        // Attach any orphan folders (e.g. from hand-edited JSON) to root so nothing vanishes.
        let orphan_folders: Vec<String> = self
            .folders
            .iter()
            .filter(|f| !seen_folders.contains(&f.id))
            .map(|f| f.id.clone())
            .collect();
        for fid in orphan_folders {
            if seen_folders.insert(fid.clone()) {
                out.entry(SECTION_ROOT_KEY.to_owned())
                    .or_default()
                    .push(OrganizedEntry::Folder { id: fid.clone() });
                visit_container(
                    self,
                    &fid,
                    &valid_item_set,
                    &folder_ids,
                    &mut seen_folders,
                    &mut seen_items,
                    &mut out,
                );
            }
        }

        // Collect newly discovered items not yet placed in `children`.
        let missing_items: Vec<OrganizedEntry> = valid_items
            .iter()
            .filter(|k| !seen_items.contains(k.as_str()))
            .map(|k| OrganizedEntry::Item { key: k.clone() })
            .collect();
        if !missing_items.is_empty() {
            let root_list = out.entry(SECTION_ROOT_KEY.to_owned()).or_default();
            if insert_new_at_top {
                let insert_pos = root_list
                    .iter()
                    .take_while(|e| matches!(e, OrganizedEntry::Folder { .. }))
                    .count();
                for (offset, entry) in missing_items.into_iter().enumerate() {
                    root_list.insert(insert_pos + offset, entry);
                }
            } else {
                root_list.extend(missing_items);
            }
        }
        out
    }

    pub fn validate(&self, field: &'static str) -> Result<(), ProjectError> {
        let mut seen = HashSet::new();
        for f in &self.folders {
            if f.id.trim().is_empty()
                || f.name.trim().is_empty()
                || f.name.contains('/')
                || f.name.contains('\\')
                || f.name.contains('\0')
                || !seen.insert(f.id.as_str())
            {
                return Err(ProjectError::InvalidPath {
                    field,
                    value: f.id.clone(),
                });
            }
        }
        // Verify no duplicate parent ownership or folder parent cycles exist.
        let mut parent_of: BTreeMap<&str, &str> = BTreeMap::new();
        for (pk, entries) in &self.children {
            for e in entries {
                if let OrganizedEntry::Folder { id } = e
                    && parent_of.insert(id.as_str(), pk.as_str()).is_some()
                {
                    return Err(ProjectError::InvalidPath {
                        field,
                        value: format!("duplicate parent for folder {id}"),
                    });
                }
            }
        }
        for f in &self.folders {
            let mut cur = f.id.as_str();
            let mut visited = HashSet::new();
            while let Some(&p) = parent_of.get(cur) {
                if !visited.insert(cur) {
                    return Err(ProjectError::InvalidPath {
                        field,
                        value: format!("cycle at folder {cur}"),
                    });
                }
                cur = p;
            }
        }
        Ok(())
    }
}

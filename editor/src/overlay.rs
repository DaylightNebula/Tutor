use anarchy::{Component, ComponentMeta, EntityID, World};
use gearbox::ui::{AlignItems, Display, Node, Rect, UiBundle, px, themed};

use crate::training;

/// Space between the overlay and the top right corner of the graph, in logical pixels.
const OVERLAY_MARGIN: f32 = 8.0;

/// Marks the root of a design's overlay.
#[derive(Debug, Clone, Copy, Component)]
struct OverlayRoot;

/// Marks every panel opened from the overlay's button bar, so opening one closes the others.
#[derive(Debug, Clone, Copy, Component)]
pub(crate) struct OverlayPanel;

/// Builds the overlay drawn in the top right of a design's graph: a bar with the TRAIN button
/// over its closed panel, built by `training::train_panel`.  Training is left out of web builds,
/// where it would run on the page's only thread and freeze it, so they get no overlay.
pub fn overlay() -> Option<UiBundle> {
    if cfg!(target_arch = "wasm32") { return None }
    Some(UiBundle::new(Node::column()
        .gap(px(4.0))
        .align(AlignItems::End)
        .absolute(Rect::new_top_right(px(OVERLAY_MARGIN), px(OVERLAY_MARGIN))))
        .with(OverlayRoot)
        .child(themed::row().child(training::train_button()))
        .child(training::train_panel()))
}

/// Shows or hides the panel marked with `P` in the overlay holding `entity`.  Showing it hides
/// the overlay's other panels.
pub(crate) fn toggle_panel<P: ComponentMeta + Sync>(world: &World, entity: EntityID) {
    let Some(overlay) = overlay_of(world, entity) else { return };
    let panels: Vec<EntityID> = world
        .hierarchy()
        .descendants(overlay)
        .filter(|id| has::<OverlayPanel>(world, *id))
        .collect();
    let Some(panel) = panels
        .iter()
        .copied()
        .find(|id| has::<P>(world, *id)) else { return };

    // flip the panel, then close the others if it opened
    let opened = match world.handle(panel).get::<&mut Node>() {
        Ok(Some(mut node)) => {
            let opened = *node.style().display() == Display::None;
            node.style_mut().set_display(if opened { Display::Flex } else { Display::None });
            opened
        }
        _ => return
    };
    if !opened { return }
    for other in panels.into_iter().filter(|id| *id != panel) {
        if let Ok(Some(mut node)) = world.handle(other).get::<&mut Node>() {
            node.style_mut().set_display(Display::None);
        }
    }
}

/// The root of the overlay `entity` is in, if any.
pub(crate) fn overlay_of(world: &World, entity: EntityID) -> Option<EntityID> {
    std::iter::once(entity)
        .chain(world
            .hierarchy()
            .ancestors(entity))
        .find(|id| has::<OverlayRoot>(world, *id))
}

/// Whether `entity` has a `T`.
pub(crate) fn has<T: ComponentMeta + Sync>(world: &World, entity: EntityID) -> bool {
    world
        .handle(entity)
        .get::<&T>()
        .ok()
        .flatten()
        .is_some()
}

/// A copy of `entity`'s `T`, if it has one.
pub(crate) fn component<T: ComponentMeta + Clone + Sync>(world: &World, entity: EntityID) -> Option<T> {
    world
        .handle(entity)
        .get::<&T>()
        .ok()
        .flatten()
        .map(|found| found.clone())
}

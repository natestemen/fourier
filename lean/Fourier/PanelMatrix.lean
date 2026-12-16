import Fourier.PanelSpectator

/-!
# Matrix elements of a complete compressed panel

Projection on any destination chain of the required lengths gives
the Young block exchange on the image times exactly the inner product
of virtual prefixes. The second chain cancels even for arbitrary
superpositions on both boundaries.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Series
open Contents RectangleSchedule.Geometry

variable {n k r q : ℕ} (X Y : Series (n+k) r) (V W : Series (n+k) q)
  (Z : Plan r) (start : V.cut 0 = n)
  (e : X.cut 0 = Y.cut 0)
  (lengths : ∀ i : Fin r, Y.amount (Z.perm i).val = X.amount i.val)
  (posX : ∀ i < r, X.sign i = .horizontal)
  (posY : ∀ i < r, Y.sign i = .horizontal)
  (neg : ∀ j < q, V.sign j = .vertical)
  (negW : ∀ j < q, W.sign j = .vertical)
  (sizes : ∀ j ≤ q, V.cut j = W.cut j)

include e lengths posX posY neg negW sizes in
theorem projected (z w z' w' : Root) :
    let F := V.colors start
    let D := X.transported Z
    (∑ T : F.Record D, ∑ l,
      conj (F.read D (Y.pair W z' w') T l) *
        F.central (X.alignment Z).bands (X.order Z) (F.read X.labels (X.pair V z w)) T l) =
      if ∀ i ≤ q, V.D i = W.D i then
       (∑ t : Tableau V.top,
        conj (Y.wave z' t) * X.moved (X.physical Z).perm z ⟨V.top,t⟩) *
        rootDot (V.D 0) w' w
      else 0 := by
  let F := V.colors start
  have hx := X.horizontal V X.labels_within posX z w
  have hy := Y.horizontal W (X.destination_within Y Z e lengths) posY z' w'
  have ax : F.Alternating (X.pair V z w) := V.alternating start neg _ _
  have ay : F.Alternating (Y.pair W z' w') := V.alt_transport W start sizes negW _ _
  have central : F.central (X.alignment Z).bands (X.order Z) (F.read X.labels (X.pair V z w)) =
      F.read (X.transported Z) (left (X.physical Z).perm (X.pair V z w)) :=
    F.central_eq _ _ hx ax (X.ordered_output Z)
  dsimp only
  rw [central,F.read_parseval _ (X.ordered_output Z) hy ((X.order Z).positive hx) ay
    (F.alternating_left ax _),X.seed_motion V]
  exact V.seed_cross W sizes (fun j h => (neg j h).trans (negW j h).symm) _ _ _ _

end Fourier.Young.Cut.Panel.Series

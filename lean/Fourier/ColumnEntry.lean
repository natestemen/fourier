import Fourier.FrontierFinite
import Fourier.ColumnStrip

/-!
# Entries of an open column

A segment is a chronological prefix of a ready cut, with an arbitrary
list of later cells left unprocessed. For decreasing public vertices
each intermediate shape is forced by an endpoint. This allows direct
evaluation of its matrix entries on the geometric cuts.
-/

noncomputable section
open scoped Classical Matrix

namespace Fourier.RectangleSchedule
open Edge DiagramWindow

variable {r q j : ℕ} {a b d : Frontier} {c : Cell} {cs ds : List Cell}

/-- A prefix of a path. Its terminal cut still carries the bits of `ds`. -/
inductive Segment (r q : ℕ) (ds : List Cell) : Frontier → List Cell → Frontier → Type
  | nil (a) : Segment r q ds a [] a
  | cons {a b d c cs} (av : Ready r q a (c :: (cs ++ ds))) (adj : Adjacent r c a b)
      (rest : Segment r q ds b cs d) : Segment r q ds a (c :: cs) d

theorem Route.segment (p : Route r a cs b) (av : Ready r q a (cs ++ ds)) :
    Nonempty (Segment r q ds a cs b) := by
  induction p with
  | nil => exact ⟨.nil _⟩
  | cons step _ ih =>
    obtain ⟨t⟩ := ih (av.advance step)
    exact ⟨.cons av step t⟩

namespace Segment

variable {L : Bases}

def product (K : Layer r q L) :
    {a : Frontier} → {cs : List Cell} → {b : Frontier} → Segment r q ds a cs b →
      (L a (cs ++ ds) → ℂ) →ₗ[ℂ] (L b ds → ℂ)
  | _, _, _, .nil _ => LinearMap.id
  | _, _, _, .cons av adj t => (t.product K).comp (K av adj)

def appendPath : {a : Frontier} → {cs : List Cell} → {b : Frontier} →
    Segment r q ds a cs b → Path r q b ds d → Path r q a (cs ++ ds) d
  | _, _, _, .nil _, p => p
  | _, _, _, .cons av adj t, p => .cons av adj (t.appendPath p)

theorem product_append (K : Layer r q L) (t : Segment r q ds a cs b) (p : Path r q b ds d) :
    (t.appendPath p).product K = (p.product K).comp (t.product K) := by
  induction t with
  | nil => rfl
  | cons av adj t ih =>
    change ((t.appendPath p).product K).comp (K av adj) = _
    rw [ih]
    rfl

end Segment

theorem Split.layer_single {I O : Type} (z : Split I O) (s : z.Sector) (P : (z.tile s).Source) :
    z.layer (Pi.single (z.incoming ⟨s,P⟩) 1) =
      ∑ Q, (z.tile s).compressed Q P • (Pi.single (z.outgoing ⟨s,Q⟩) 1 : O → ℂ) := by
  funext y
  obtain ⟨⟨t,Q⟩,rfl⟩ := z.outgoing.surjective y
  rw [z.layer_at, Matrix.mulVec,dotProduct]
  by_cases h : t = s
  · subst t
    simp [Finset.sum_apply, Pi.single_apply, z.incoming.injective.eq_iff,
      z.outgoing.injective.eq_iff, Sigma.mk.injEq, eq_comm]
  · simp [Finset.sum_apply, z.incoming.injective.eq_iff,
      z.outgoing.injective.eq_iff, Sigma.mk.injEq, h]

namespace Geometry

variable {g : Geometry} {k : ℕ} {es : List Cell}

/-- Active hit or zero. The default is immaterial for a cell in the segment. -/
def booked (T : BitTable cs) (c : Cell) : ℕ :=
  if h : c ∈ cs then (if T ⟨c,h⟩ then 1 else 0) else 0

def width (r : ℕ) (x : g.Cut a cs) (c : Cell) : ℕ :=
  (x.shape (vertex r c - 1)).card + booked x.bits c - (x.shape (vertex r c)).card

/-- Read a cell directly from the old and new paths, without inverting
a local label or summing over possible intermediate shapes. -/
def face (r : ℕ) (x : g.Cut a cs) (y : g.Cut b ds) (c : Cell) : Face :=
  ⟨width r x c,x.shape (vertex r c),x.shape (vertex r c - 1),
    y.shape (vertex r c + 1),y.shape (vertex r c)⟩

def faceEntry (r : ℕ) (x : g.Cut a cs) (y : g.Cut b ds) (c : Cell) : ℂ :=
  (face r x y c).coeff (g.sign (col c.2))

/-- All later matching bits and every vertex outside the processed
segment must occur identically at the two ends. -/
structure Unchanged (r : ℕ) (cs : List Cell) (x : g.Cut a (cs ++ ds))
    (y : g.Cut b ds) : Prop where
  bits : ∀ u : {c // c ∈ ds}, x.bits ⟨u.val,List.mem_append_right _ u.property⟩ = y.bits u
  shape : ∀ i, (∀ t ∈ cs, i ≠ vertex r t) → x.shape i = y.shape i

theorem Unchanged.nil (x y : g.Cut a ds) : Unchanged r [] x y ↔ y = x := by
  constructor
  · intro e
    exact (Cut.ext (funext e.bits) (funext (fun i => e.shape i (by simp)))).symm
  · rintro rfl
    exact ⟨fun _ => rfl,fun _ _ => rfl⟩

theorem booked_tail (fresh : c ∉ cs) (T : BitTable (c::cs)) {t : Cell} (ht : t ∈ cs) :
    booked (expose fresh T).2 t = booked T t := by
  rw [booked,booked,dif_pos ht,dif_pos (List.mem_cons_of_mem c ht)]
  rfl

variable (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k)

theorem before_left (P : (physicalTile z).Source) {i : ℕ} (h : i ≠ k+1) :
    (before step opp fresh z P).shape i = z.val.shape i := by
  exact Function.update_of_ne h _ _

theorem before_bits (P : (physicalTile z).Source) :
    (expose fresh (before step opp fresh z P).bits).2 = z.val.bits := by
  let u := bit (z.val.shape k) (signedIncoming z.property (g.rowSize c z.val.bits) P).val
    (g.rowSize c z.val.bits)
  exact congrArg Prod.snd ((expose fresh).apply_symm_apply (u,z.val.bits))

theorem before_width (P : (physicalTile z).Source) (hk : k + 1 = vertex r c) :
    width r (before step opp fresh z P) c = g.rowSize c z.val.bits := by
  let x := before step opp fresh z P
  have h := ((input_iff opp fresh x.bits _ _ _).mp
    ⟨x.link _ _ step.first,x.link _ _ step.second⟩).2.2.2
  change width r x c = _
  rw [width,← hk,Nat.add_sub_cancel,booked,dif_pos List.mem_cons_self]
  change (x.shape k).card + (if (expose fresh x.bits).1 then 1 else 0) -
    (x.shape (k+1)).card = _
  rw [h,Nat.add_sub_cancel_left,before_bits]


/-- Summing over the emitted labels with a fixed peak selects exactly the
inverse peak label, or gives zero if there is no such label. -/
theorem select_peak (P : (physicalTile z).Source) (B : YoungDiagram) (w : ℂ) :
    (∑ Q, (physicalTile z).compressed Q P *
      (if (signedOutgoing z.property (g.rowSize c z.val.bits) Q).val = B then w else 0)) =
    OpenCell.coefficient (g.sign (col c.2)) (g.rowSize c z.val.bits)
      (signedIncoming z.property (g.rowSize c z.val.bits) P).val
      (z.val.shape k) (z.val.shape (k+2)) B * w := by
  let h := g.rowSize c z.val.bits
  let peak := signedOutgoing z.property h
  let valley := signedIncoming z.property h P
  by_cases ok : OpenCell.admissible (g.sign (col c.2)) h valley.val
      (z.val.shape k) (z.val.shape (k+2)) B
  · let T : SignedPeak (g.sign (col c.2)) (z.val.shape k) (z.val.shape (k+2)) h :=
      ⟨B,ok.2⟩
    obtain ⟨Q,hQ⟩ := peak.surjective T
    have eq : (signedOutgoing z.property h Q).val = B := congrArg Subtype.val hQ
    rw [Fintype.sum_eq_single Q,if_pos eq,← eq]
    exact congrArg (· * w) (OpenCell.coefficient_labels z.property Q P).symm
    intro Q' h'
    have ne : (signedOutgoing z.property h Q').val ≠ B := by
      intro hh
      exact h' (peak.injective (Subtype.ext (hh.trans eq.symm)))
    rw [if_neg ne,mul_zero]
  · rw [OpenCell.off_domain ok,zero_mul]
    apply Finset.sum_eq_zero
    intro Q _
    have ne : (signedOutgoing z.property h Q).val ≠ B := by
      intro hh
      subst B
      exact ok ⟨valley.property,(peak Q).property⟩
    rw [if_neg ne,mul_zero]

section Decreasing

variable (step' : SwapAt c a b k) (fresh' : c ∉ cs ++ ds)
  (u : g.ActiveSector a c (cs ++ ds) k)
  (P : (physicalTile u).Source) (Q : (physicalTile u).Target)
  (y : g.Cut d ds) (hk : k+1 = vertex r c)
  (down : ∀ t ∈ cs, vertex r t < vertex r c)

include hk down in
theorem future_face {t : Cell} (ht : t ∈ cs) :
    face r (after step' opp fresh' u Q) y t =
      face r (before step' opp fresh' u P) y t := by
  have lt := down _ ht
  have shapes (i : ℕ) (hi : i ≠ k+1) :
      (after step' opp fresh' u Q).shape i = (before step' opp fresh' u P).shape i := by
    obtain ⟨x,z⟩ := exterior_shapes step' opp fresh' u P Q i hi
    exact z.trans x.symm
  obtain ⟨e₁,e₂⟩ := future_hits step' opp fresh' u P Q
  rw [face,face,width,width,shapes _ (show vertex r t ≠ k+1 by omega),
    shapes _ (show vertex r t - 1 ≠ k+1 by omega),e₂,← e₁,
    booked_tail fresh' _ (List.mem_append_left _ ht)]

include hk down in
theorem unchanged_next :
    Unchanged r cs (after step' opp fresh' u Q) y ↔
    Unchanged r (c::cs) (before step' opp fresh' u P) y ∧
      (signedOutgoing u.property (g.rowSize c u.val.bits) Q).val = y.shape (k+1) := by
  have shapes (i : ℕ) (hi : i ≠ k+1) :
      (after step' opp fresh' u Q).shape i = (before step' opp fresh' u P).shape i := by
    obtain ⟨x,z⟩ := exterior_shapes step' opp fresh' u P Q i hi
    exact z.trans x.symm
  have bits := (future_hits step' opp fresh' u P Q).2.trans
    (before_bits step' opp fresh' u P).symm
  constructor
  · intro h
    refine ⟨⟨fun v => ?_,fun i hi => ?_⟩,?_⟩
    · have he := h.bits v
      rw [bits] at he
      exact he
    · rw [← shapes _ (by rw [hk]; exact hi c List.mem_cons_self)]
      exact h.shape i (fun t ht => hi _ (List.mem_cons_of_mem _ ht))
    · rw [← after_middle step' opp fresh' u Q]
      exact h.shape _ (fun t ht => by rw [hk]; exact (down t ht).ne.symm)
  · rintro ⟨h,he⟩
    refine ⟨fun v => ?_,fun i hi => ?_⟩
    · rw [bits]
      exact h.bits v
    · by_cases e : i = k+1
      · subst i
        rw [after_middle,he]
      rw [shapes i e]
      apply h.shape
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · rwa [← hk]
      · exact hi t ht


/-- The closed formula for a segment, including its spectator delta. -/
def kernel (r : ℕ) (cs : List Cell) (x : g.Cut a (cs ++ ds)) (y : g.Cut b ds) : ℂ :=
  if Unchanged r cs x y then (cs.map (faceEntry r x y)).prod else 0

include hk down in
theorem kernel_step :
    (∑ Q, (physicalTile u).compressed Q P * kernel r cs (after step' opp fresh' u Q) y) =
       kernel r (c::cs) (before step' opp fresh' u P) y := by
  let x := before step' opp fresh' u P
  let w := (cs.map (faceEntry r x y)).prod
  have tail (Q : (physicalTile u).Target) :
      (cs.map (faceEntry r (after step' opp fresh' u Q) y)).prod = w := by
    apply congrArg List.prod
    apply List.map_congr_left
    intro t ht
    rw [faceEntry,faceEntry,future_face opp step' fresh' u P Q y hk down ht]
  simp only [kernel,unchanged_next opp step' fresh' u P _ y hk down,tail]
  by_cases equal : Unchanged r (c::cs) (before step' opp fresh' u P) y
  · simp only [equal,true_and,if_true,List.map_cons,List.prod_cons]
    rw [select_peak]
    have s := equal.shape (k+2) (by
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · omega
      · have := down _ ht
        omega)
    have hr : y.shape (k+2) = u.val.shape (k+2) :=
      s.symm.trans (before_left step' opp fresh' u P (by omega))
    rw [faceEntry,Face.coeff,face]
    dsimp only
    erw [before_width step' opp fresh' u P hk,← hk,Nat.add_sub_cancel,
      before_middle,before_left step' opp fresh' u P (show k ≠ k+1 by omega),hr]
    rfl
  · simp [equal]

end Decreasing

/-- Evaluation on arbitrary endpoint labels, with every intermediate
sum eliminated. There is no assumption that a geometric continuation
through the endpoint labels exists or that its amplitude is nonzero. -/
theorem segment_entry (signs : g.Opposite r q) (p : Segment r q ds a cs b)
    (down : cs.Pairwise (fun c t => vertex r t < vertex r c))
    (x : g.Cut a (cs ++ ds)) (y : g.Cut b ds) :
    p.product (compressed (splits signs)) (Pi.single x 1) y = kernel r cs x y := by
  induction p with
  | nil =>
    change (Pi.single x 1 : _ → ℂ) y = _
    simp [Pi.single_apply,kernel,Unchanged.nil]
  | @cons a b d c cs av adj p ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp down
    let k := vertex r c - 1
    let step := av.swapAt adj
    let opp := signs _ av.fresh.1 _ av.fresh.2.1
    let fresh := av.fresh.2.2
    have hk : k+1 = vertex r c := Nat.sub_add_cancel adj.positions.1
    obtain ⟨⟨z,P⟩,rfl⟩ := (swap step opp fresh).incoming.surjective x
    change p.product (compressed (splits signs))
      ((swap step opp fresh).layer (Pi.single ((swap step opp fresh).incoming ⟨z,P⟩) 1)) y = _
    rw [Split.layer_single,map_sum,Finset.sum_apply]
    refine Eq.trans ?_ (kernel_step opp step fresh z P y hk head)
    apply Finset.sum_congr rfl
    intro Q _
    rw [map_smul,Pi.smul_apply,smul_eq_mul]
    exact congrArg (_ * ·) (ih tail (after step opp fresh z Q) y)


end Geometry

def remainingColumns (r q j : ℕ) :=
  (List.range' j (q-j)).flatMap (column r)

theorem cells_split (r : ℕ) (hj : j ≤ q) :
    cells r q = cells r j ++ remainingColumns r q j := by
  have eq : List.range q = List.range j ++ List.range' j (q-j) := by
    rw [List.range'_eq_map_range, ← List.range_add, Nat.add_sub_of_le hj]
  unfold cells remainingColumns
  rw [eq,List.flatMap_append]

theorem column_start (r : ℕ) (hj : j < q) :
    Ready r q (seam r q j) (column r j ++ remainingColumns r q (j+1)) := by
  refine ⟨cells r j,?_,completed r hj.le⟩
  rw [cells_split r hj,cells_succ,List.append_assoc]

def crossing (r : ℕ) (hj : j < q) :
    Segment r q (remainingColumns r q (j+1)) (seam r q j) (column r j) (seam r q (j+1)) :=
  Classical.choice ((traverse_column r hj).segment (column_start r hj))

theorem column_descending (r j : ℕ) :
    (column r j).Pairwise (fun c t => vertex r t < vertex r c) := by
  rw [column,List.pairwise_map,List.pairwise_iff_getElem]
  intro i k hi hk lt
  simp only [List.length_range] at hi hk
  simp only [List.getElem_range,vertex]
  omega

namespace Geometry

variable {g : Geometry}

abbrev ColumnStart (g : Geometry) (r q j : ℕ) :=
  g.Cut (seam r q j) (column r j ++ remainingColumns r q (j+1))

abbrev ColumnEnd (g : Geometry) (r q j : ℕ) :=
  g.Cut (seam r q (j+1)) (remainingColumns r q (j+1))

def columnFaces (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j) : List Face :=
  (column r j).map (face r x y)

def columnMap (signs : g.Opposite r q) (hj : j < q) :
    (g.ColumnStart r q j → ℂ) →ₗ[ℂ] (g.ColumnEnd r q j → ℂ) :=
  (crossing r hj).product (compressed (splits signs))

/-- Exactly the vertices `j+1,...,j+r` can change. -/
theorem unchanged_column (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j) :
    Unchanged r (column r j) x y ↔
      (∀ u : {c // c ∈ remainingColumns r q (j+1)},
        x.bits ⟨u.val,List.mem_append_right _ u.property⟩ = y.bits u) ∧
      (∀ i, i ≤ j ∨ r+j < i → x.shape i = y.shape i) := by
  constructor
  · intro h
    refine ⟨h.bits,fun i hi => h.shape i ?_⟩
    intro t ht
    obtain ⟨lt,eq⟩ := mem_column.mp ht
    unfold vertex
    omega
  · rintro ⟨bits,shapes⟩
    refine ⟨bits, fun i hi => shapes i ?_⟩
    by_contra! e
    have ne := hi (r+j-i,j) (mem_column.mpr ⟨by dsimp; omega,rfl⟩)
    simp only [vertex] at ne
    omega

/-- Matrix entry of one complete column of the public schedule. The
labels are the actual geometric paths, including every unprocessed bit. -/
theorem column_entry (signs : g.Opposite r q) (hj : j < q)
    (x : g.ColumnStart r q j) (y : g.ColumnEnd r q j) :
    columnMap signs hj (Pi.single x 1) y =
      if Unchanged r (column r j) x y then
        ((columnFaces x y).map (Face.coeff (g.sign (col j)))).prod
      else 0 := by
  rw [columnMap,segment_entry signs _ (column_descending r j),kernel,columnFaces,List.map_map]
  suffices h : (column r j).map (faceEntry r x y) =
      (column r j).map (Face.coeff (g.sign (col j)) ∘ face r x y) by rw [h]
  apply List.map_congr_left
  intro t ht
  rw [faceEntry,(mem_column.mp ht).2]
  rfl

end Geometry
end Fourier.RectangleSchedule

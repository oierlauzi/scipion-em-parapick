# **************************************************************************
# *
# * Authors: Oier Lauzirika Zarrabeitia (olauzirika@cnb.csic.es)
# *
# * Spanish National Center for Biotechnology (CNB)
# *
# * This program is free software; you can redistribute it and/or modify
# * it under the terms of the GNU General Public License as published by
# * the Free Software Foundation; either version 3 of the License, or
# * (at your option) any later version.
# *
# * This program is distributed in the hope that it will be useful,
# * but WITHOUT ANY WARRANTY; without even the implied warranty of
# * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# * GNU General Public License for more details.
# *
# * You should have received a copy of the GNU General Public License
# * along with this program; if not, write to the Free Software
# * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# * 02111-1307  USA
# *
# *  All comments concerning this program package may be sent to the
# *  e-mail address 'scipion@cnb.csic.es'
# *
# **************************************************************************
import logging
import os
from collections import defaultdict
from enum import Enum

import numpy as np
import pyworkflow.protocol.params as params
from pwem.protocols import EMProtocol
from pyworkflow import BETA
from pyworkflow.object import Float, Integer
from pyworkflow.protocol.constants import STEPS_PARALLEL
from pyworkflow.utils import cleanPath, makePath
from scipy.stats import gaussian_kde
from tomo.constants import CENTER_GRAVITY
from tomo.objects import (Coordinate3D, SetOfCoordinates3D, SetOfTiltSeriesCoordinates,
                          SetOfTomograms, TiltSeriesCoordinate)
from tomo.protocols import ProtTomoBase

from .. import Plugin
from ..constants import DEFAULT_VERSION, PARAPICK_LEOPARD
from ..convert import star
from ..convert.naming import batches

logger = logging.getLogger(__name__)


class ParapickMatchParticlesOutputs(Enum):
    tiltSeriesCoordinates = SetOfTiltSeriesCoordinates
    coordinates3D = SetOfCoordinates3D


class ParapickProtMatchParticles(EMProtocol, ProtTomoBase):
    """ Score localized particles by matching the template over all the tilt images of
    their tilt-series at once, with one orientation shared by all of them.

    On binned, low-dose tilt images, 2D template matching finds the dense objects of the
    size of the particle, and so does "parapick - localize" from its peaks: one tilt image
    rarely holds enough signal to find the orientation of a particle. With a single
    orientation for all the tilt images, the template tells the particle from other dense
    objects. The score of each particle becomes the matched-filter score of its tilt-series
    (in standard deviations of the noise), its position is refined and duplicates are removed.

    Give it all the particles of "parapick - localize" (run with no minimum score): the
    selection is done here.

    Projections and CTF are computed with the libraries of Leopard-EM (Lucas lab, UC
    Berkeley): please cite Giammar et al. (2026), Acta Cryst. D 82, 30-42.

    Needs the optional binary: scipion3 installb parapick-leopard-<version>.
    """
    _label = 'score particles (multi-tilt template matching)'
    _references = ['Giammar2026', 'Grant2015', 'deIsidroGomez2026parapick']
    _devStatus = BETA
    _possibleOutputs = ParapickMatchParticlesOutputs
    stepsExecutionMode = STEPS_PARALLEL

    INPUT_FOLDER = 'parapick_input'  # Kept to inspect or rerun ParaPick by hand

    # -------------------------- DEFINE param functions ----------------------
    def _defineParams(self, form):
        form.addSection(label='Input')
        form.addParam('inputCoordinates', params.PointerParam,
                      pointerClass=SetOfTiltSeriesCoordinates, important=True,
                      label='Localized particles',
                      help='Tilt-series coordinates of "parapick - localize", run with no '
                           'minimum score (negative): every position is scored here.')
        form.addParam('inputMatchTemplate', params.PointerParam,
                      pointerClass='ParapickProtMatchTemplate', important=True,
                      label='Template matching run',
                      help='The "parapick - template matching" run the particles come from. '
                           'It provides the tilt images, their CTF and dose, the template, '
                           'the particle diameter and the thickness of the sample.')
        form.addParam('inputTomograms', params.PointerParam,
                      pointerClass=SetOfTomograms, allowsNull=True,
                      label='Tomograms (optional)',
                      help='If given, the particles are also output as 3D coordinates on them '
                           '(matched by tsId).')
        form.addParam('boxSize', params.FloatParam, default=300.0,
                      label='Box size (Å)',
                      validators=[params.Positive],
                      help='Box size of the output 3D coordinates.')

        form.addSection(label='Search')
        form.addParam('binning', params.IntParam, default=-1,
                      label='Binning factor',
                      help='Match on the tilt images binned by this factor. Negative: the '
                           'binning of the template matching run.')
        form.addParam('resolution', params.FloatParam, default=-1,
                      label='Resolution (Å)',
                      help='Low-pass of the match. The orientation of a particle is found '
                           'from its shape at this resolution. Negative: four binned pixels.')
        form.addParam('angularStep', params.FloatParam, default=-1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Angular step (deg)',
                      help='Step of the orientations. Negative: one resolution element at '
                           'the surface of the particle.')
        form.addParam('searchRange', params.FloatParam, default=-1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Search range (Å)',
                      help='Largest shift of a particle along each axis. Negative: twice '
                           'the resolution.')
        form.addParam('minSeparation', params.FloatParam, default=-1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Minimum separation (Å)',
                      help='Of the matches closer than this, only the best is kept. '
                           'Negative: half the particle diameter. 0 keeps all.')

        form.addSection(label='Selection')
        form.addParam('minScore', params.FloatParam, default=-1,
                      label='Minimum score',
                      help='Keep the particles whose match is at least this many standard '
                           'deviations of the noise. Positions with no particle score the '
                           'best of millions of orientations and shifts of noise (about 6-7). '
                           'Negative: automatic, 2.5 deviations above the noise of each '
                           'tilt-series, taken from its own scores (their main peak). '
                           '0: keep all, e.g. to score them again with a finer resolution '
                           'and a shorter search range in a second run.')
        form.addParam('topN', params.IntParam, default=-1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Particles per tilt-series',
                      help='Keep the N best particles of each tilt-series. Negative: all.')

        form.addSection(label='Compute')
        form.addHidden(params.GPU_LIST, params.StringParam, default='0',
                       label='GPU IDs')
        form.addParam('batchSize', params.IntParam, default=1,
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Tilt-series per step',
                      validators=[params.GE(1)],
                      help='Tilt-series are matched in batches of this size, one ParaPick '
                           'run (and one GPU) per batch.')
        form.addParam('extraParams', params.StringParam, default='',
                      expertLevel=params.LEVEL_ADVANCED,
                      label='Additional parameters',
                      help='Extra arguments for "parapick match-particles".')
        form.addParallelSection(threads=1, mpi=0)

    # -------------------------- INSERT steps functions ----------------------
    def _insertAllSteps(self):
        convertId = self._insertFunctionStep(self.convertInputStep, needsGPU=False)
        tsIds = sorted(self._getTsIds())
        runIds = [self._insertFunctionStep(self.matchStep, i, batch,
                                           prerequisites=[convertId], needsGPU=True)
                  for i, batch in enumerate(batches(tsIds, self.batchSize.get()))]
        self._insertFunctionStep(self.createOutputStep, self.minScore.get(), self.topN.get(),
                                 prerequisites=runIds, needsGPU=False)

    # --------------------------- STEPS functions ----------------------------
    def convertInputStep(self):
        """ Write the particles of each batch of tilt-series, in centred Å. """
        byTs = defaultdict(list)
        for i, coord in enumerate(self.inputCoordinates.get().iterItems(), start=1):
            x, y, z = coord.getPosition(1.0)
            particleId = getattr(coord, '_ppkParticleId', None)
            byTs[coord.getTsId()].append(star.Particle(
                tsId=coord.getTsId(),
                particleId=particleId.get() if particleId is not None else i,
                x=x, y=y, z=z, score=None, support=None))
        makePath(self._getInputPath())
        tsIds = sorted(self._getTsIds())
        for i, batch in enumerate(batches(tsIds, self.batchSize.get())):
            star.writeParticlesStar(self._getParticlesFn(i),
                                    [p for tsId in batch for p in byTs[tsId]])

    def matchStep(self, batchIndex, tsIds):
        outDir = self._getBatchPath(batchIndex)
        cleanPath(outDir)
        makePath(outDir)
        Plugin.runParapick(self, self._getMatchArgs(batchIndex))

    def createOutputStep(self, minScore=None, topN=None):
        particles = []
        for name in sorted(os.listdir(self._getExtraPath())):
            fn = self._getExtraPath(name, 'particles.star')
            if name.startswith('batch_') and os.path.exists(fn):
                particles += star.readParticlesStar(fn)
        particles = self._select(particles)

        # The pointer and not the set: the output must point to the tilt-series as its input does
        tsPointer = self.inputCoordinates.get()._SetOfTiltSeriesPointer
        tsCoords = self._createSet(SetOfTiltSeriesCoordinates, 'tsCoordinates%s.sqlite', '')
        tsCoords.setSetOfTiltSeries(tsPointer)
        for p in particles:
            coord = TiltSeriesCoordinate()
            coord.setTsId(p.tsId)
            coord.setPosition(p.x, p.y, p.z, 1.0)
            coord.setScore(p.score if p.score is not None else 0.0)
            coord._ppkParticleId = Integer(p.particleId)
            tsCoords.append(coord)
        outputs = {ParapickMatchParticlesOutputs.tiltSeriesCoordinates.name: tsCoords}

        tomoSet = self.inputTomograms.get()
        if tomoSet is not None:
            tomograms = {tomo.getTsId(): tomo.clone() for tomo in tomoSet.iterItems()}
            tomoSr = tomoSet.getSamplingRate()
            coords3D = self._createSetOfCoordinates3D(self.inputTomograms)
            coords3D.setSamplingRate(tomoSr)
            coords3D.setBoxSize(int(round(self.boxSize.get() / tomoSr)))
            for p in particles:
                tomo = tomograms.get(p.tsId)
                if tomo is None:
                    continue
                coord = Coordinate3D()
                coord.setVolume(tomo)
                coord.setPosition(p.x / tomoSr, p.y / tomoSr, p.z / tomoSr, CENTER_GRAVITY)
                coord.setScore(p.score if p.score is not None else 0.0)
                coord._ppkParticleId = Integer(p.particleId)
                coord._ppkMatchScore = Float(p.score if p.score is not None else 0.0)
                coords3D.append(coord)
            outputs[ParapickMatchParticlesOutputs.coordinates3D.name] = coords3D

        self._defineOutputs(**outputs)
        for out in outputs.values():
            self._defineSourceRelation(self.inputCoordinates, out)
        if tomoSet is not None:
            self._defineSourceRelation(
                self.inputTomograms, outputs[ParapickMatchParticlesOutputs.coordinates3D.name])

    # --------------------------- UTILS functions ----------------------------
    def _getMatchTemplate(self):
        return self.inputMatchTemplate.get()

    def _getTsIds(self):
        return set(self.inputCoordinates.get().getUniqueValues('_tsId'))

    def _getBinning(self):
        binning = self.binning.get()
        return binning if binning > 0 else self._getMatchTemplate().binning.get()

    def _select(self, particles):
        """ Particles above the minimum score, the best N of each tilt-series. """
        minScore, topN = self.minScore.get(), self.topN.get()
        byTs = defaultdict(list)
        for p in particles:
            byTs[p.tsId].append(p)
        selected = []
        for tsId in sorted(byTs):
            group = sorted(byTs[tsId], key=lambda q: -(q.score or 0.0))
            threshold = minScore if minScore >= 0 else \
                self.noiseThreshold([q.score or 0.0 for q in group])
            group = [q for q in group if (q.score or 0.0) >= threshold]
            logger.info('%s: %d particles score at least %.2f', tsId, len(group), threshold)
            selected += group[:topN] if topN >= 0 else group
        return selected

    @staticmethod
    def noiseThreshold(scores, sigmas=2.5):
        """ Score above which a position is unlikely to hold no particle, as noise_threshold of
        ParaPick: the scores of noise make the main peak of the distribution, described by its
        position and its width below it, which do not depend on how many particles there are. """
        scores = np.asarray(scores, dtype=float)
        if not len(scores):
            return 0.0
        if len(scores) < 3 or np.ptp(scores) == 0:
            return float(np.median(scores))
        grid = np.linspace(scores.min(), scores.max(), 512)
        peak = float(grid[np.argmax(gaussian_kde(scores)(grid))])

        def widthBelow(center):
            return float(np.sqrt(np.mean((scores[scores <= center] - center) ** 2)))

        width = widthBelow(peak)
        for _ in range(20):  # The top of a peak is flat: center it on its scores
            center = float(np.median(scores[np.abs(scores - peak) <= 2 * width]))
            shift, peak = abs(center - peak), center
            width = widthBelow(peak)
            if shift <= 1e-3 * width:
                break
        return peak + sigmas * width

    def _getInputPath(self, *paths):
        return self._getExtraPath(self.INPUT_FOLDER, *paths)

    def _getParticlesFn(self, batchIndex):
        return self._getInputPath('particles_%04d.star' % batchIndex)

    def _getBatchPath(self, batchIndex):
        return self._getExtraPath('batch_%04d' % batchIndex)

    def _getMatchArgs(self, batchIndex):
        match = self._getMatchTemplate()
        manifest = match._readManifest()
        args = ['match-particles', self._getParticlesFn(batchIndex),
                '--device', 'gpu',
                '--tomograms', os.path.abspath(match._getInputPath(match.TOMOGRAMS_STAR)),
                '--template', os.path.abspath(match._getInputPath(match.TEMPLATE)),
                '--output', os.path.join(self._getBatchPath(batchIndex), 'particles.star'),
                '--particle-diameter', match.particleDiameter.get(),
                '--symmetry', match.symmetry.get(),
                '--binning', self._getBinning()]
        if match.inputTomograms.get() is None:
            args += ['--thickness', match.thickness.get()]
        if manifest.get('dosePerTilt'):
            args += ['--dose-per-tilt', manifest['dosePerTilt']]
        if not match.energyFilter.get():
            args += ['--no-energy-filter']
        for option, param in (('--resolution', self.resolution),
                              ('--angular-step', self.angularStep),
                              ('--search-range', self.searchRange),
                              ('--min-separation', self.minSeparation)):
            if param.get() >= 0:
                args += [option, param.get()]
        return ' '.join(str(a) for a in args) + ' ' + self.extraParams.get('')

    # --------------------------- INFO functions -----------------------------
    def _validate(self):
        errors = []
        if not Plugin.isLeopardInstalled():
            errors.append('Leopard-EM is not installed for ParaPick. Install it with: '
                          'scipion3 installb %s-%s'
                          % (PARAPICK_LEOPARD, Plugin.getActiveVersion() or DEFAULT_VERSION))
        match = self._getMatchTemplate()
        if match is not None and not os.path.exists(match._getInputPath(match.TOMOGRAMS_STAR)):
            errors.append('The template matching run has not converted its input yet: '
                          'run it first.')
        return errors

    def _summary(self):
        summary = []
        for output in ParapickMatchParticlesOutputs:
            obj = getattr(self, output.name, None)
            if obj is not None:
                summary.append('%s: %d' % (output.name, obj.getSize()))
        return summary or ['Outputs not ready yet.']

    def _methods(self):
        out = getattr(self, ParapickMatchParticlesOutputs.tiltSeriesCoordinates.name, None)
        if out is None:
            return []
        return ['%d particles were selected by matching the template over all the tilt images '
                'of each tilt-series with a single orientation per particle, with ParaPick '
                '[deIsidroGomez2026parapick] and the libraries of Leopard-EM [Giammar2026].'
                % out.getSize()]
